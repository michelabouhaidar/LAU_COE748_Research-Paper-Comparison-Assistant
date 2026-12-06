"""PDF ingestion, page storage, chunking, Chroma indexing, and filtered retrieval."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import chromadb
import pymupdf
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings

from .config import Settings
from .models import Paper

MIN_PAGE_CHARS = 30  # below this a page counts as having no extractable text
LOW_TEXT_CHARS = 200  # below this a page gets an extraction warning


class IngestionError(ValueError):
    """A user-facing, actionable reason an upload was rejected."""


@dataclass
class Chunk:
    """A piece of one PDF page, stored in Chroma with its paper and page number."""
    chunk_id: str
    paper_id: str
    pdf_page: int
    start: int
    text: str


@dataclass
class SearchHit:
    """A chunk returned by a vector search, with its cosine distance."""
    chunk_id: str
    paper_id: str
    pdf_page: int
    text: str
    distance: float


def normalize_text(text: str) -> str:
    """Clean extracted PDF text: remove soft hyphens, rejoin hyphenated words, collapse spaces."""
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated line breaks
    return re.sub(r"\s+", " ", text).strip()


def chunk_page(paper_id: str, pdf_page: int, text: str, size: int, overlap: int) -> list[Chunk]:
    """Split one page into overlapping chunks that never cross the page boundary."""
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # prefer to break on whitespace
            space = text.rfind(" ", start + size // 2, end)
            if space > start:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunk_id = f"{paper_id[:16]}-p{pdf_page}-o{start}"
            chunks.append(Chunk(chunk_id, paper_id, pdf_page, start, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _collection_name(embedding_model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]", "-", embedding_model).strip("-._")
    return f"chunks-{slug}"[:60]


class PaperStore:
    """Owns PDFs and page text on disk and the Chroma collection for one embedding model."""

    def __init__(self, settings: Settings, embeddings: Embeddings, embedding_model: str | None = None):
        self.settings = settings
        self.embeddings = embeddings
        self.embedding_model = embedding_model or settings.embedding_model
        self.root = Path(settings.data_dir)
        self.papers_dir = self.root / "papers"
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.root / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            _collection_name(self.embedding_model),
            metadata={"embedding_model": self.embedding_model, "hnsw:space": "cosine"},
        )
        self.embedding_requests = 0

    # ------------------------------------------------------------------ storage

    def _dir(self, paper_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", paper_id):
            raise KeyError(f"unknown paper_id {paper_id!r}")
        return self.papers_dir / paper_id

    def _write_meta(self, paper: Paper) -> None:
        (self._dir(paper.paper_id) / "meta.json").write_text(paper.model_dump_json(indent=2), "utf-8")

    def get_paper(self, paper_id: str) -> Paper | None:
        """Return a paper's metadata, or None if it is not stored."""
        try:
            meta = self._dir(paper_id) / "meta.json"
        except KeyError:
            return None
        if not meta.exists():
            return None
        return Paper.model_validate_json(meta.read_text("utf-8"))

    def list_papers(self) -> list[Paper]:
        """Return all stored papers, sorted by title."""
        papers = []
        for d in sorted(self.papers_dir.iterdir()):
            paper = self.get_paper(d.name) if d.is_dir() else None
            if paper:
                papers.append(paper)
        return sorted(papers, key=lambda p: (p.title or p.filename).lower())

    def get_pages(self, paper_id: str) -> list[str]:
        """Return the extracted text of every page of a paper."""
        return json.loads((self._dir(paper_id) / "pages.json").read_text("utf-8"))

    def get_page_text(self, paper_id: str, pdf_page: int) -> str:
        """Return the text of one PDF page (1-based)."""
        pages = self.get_pages(paper_id)
        if not 1 <= pdf_page <= len(pages):
            raise IndexError(f"pdf_page must be between 1 and {len(pages)}")
        return pages[pdf_page - 1]

    def pdf_path(self, paper_id: str) -> Path:
        """Path of the stored copy of a paper's PDF."""
        return self._dir(paper_id) / "source.pdf"

    # ---------------------------------------------------------------- ingestion

    def _extract(self, data: bytes) -> tuple[list[str], str | None]:
        """Open and check a PDF, then return the text of each page and a title candidate."""
        if len(data) > self.settings.max_file_bytes:
            raise IngestionError(
                f"File is larger than {self.settings.max_file_mb:g} MB (MAX_FILE_MB)."
            )
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # noqa: BLE001 - any parse failure is a rejection
            raise IngestionError("The file could not be opened as a PDF.") from exc
        with doc:
            if doc.needs_pass or doc.is_encrypted:
                raise IngestionError("The PDF is encrypted. Upload an unprotected copy.")
            if doc.page_count == 0:
                raise IngestionError("The PDF has no pages.")
            if doc.page_count > self.settings.max_pages:
                raise IngestionError(
                    f"The PDF has {doc.page_count} pages; the limit is {self.settings.max_pages} (MAX_PAGES)."
                )
            pages = [normalize_text(page.get_text("text")) for page in doc]
            meta_title = (doc.metadata or {}).get("title") or None
            if not meta_title or len(meta_title.strip()) <= 5:
                meta_title = self._largest_text(doc[0])
        empty = sum(len(p) < MIN_PAGE_CHARS for p in pages)
        if sum(len(p) for p in pages) < 500 or empty > len(pages) / 2:
            raise IngestionError(
                "Little or no text could be extracted; this looks like a scanned PDF. "
                "OCR is out of scope, so upload a text-based PDF."
            )
        return pages, meta_title

    @staticmethod
    def _largest_text(page) -> str | None:
        """Title guess: the text in the largest font on page 1 (if it stands out)."""
        spans = [
            (round(s["size"], 1), s["text"].strip())
            for b in page.get_text("dict").get("blocks", [])
            for line in b.get("lines", [])
            for s in line.get("spans", [])
            if s["text"].strip()
        ]
        if not spans:
            return None
        sizes = sorted({size for size, _ in spans})
        if len(sizes) < 2:
            return None  # uniform font: no visible title
        text = " ".join(t for size, t in spans if size == sizes[-1])
        return normalize_text(text)[:200] or None

    @staticmethod
    def _guess_title(meta_title: str | None, first_page: str) -> str | None:
        """Pick a title from the PDF metadata, or from the first words before the abstract."""
        if meta_title and len(meta_title.strip()) > 5 and not meta_title.lower().endswith((".doc", ".docx", ".tex", ".dvi")):
            return meta_title.strip()[:200]
        head = re.split(r"\b(?:Abstract|ABSTRACT)\b", first_page, maxsplit=1)[0]
        words = head.split()
        return " ".join(words[:14]) + ("..." if len(words) > 14 else "") if words else None

    def ingest(self, data: bytes, filename: str) -> tuple[Paper, bool]:
        """Validate, store, chunk, and index one PDF. Returns (paper, was_new)."""
        pages, meta_title = self._extract(data)
        paper_id = hashlib.sha256(data).hexdigest()
        existing = self.get_paper(paper_id)
        if existing and existing.status == "ready" and existing.embedding_model == self.embedding_model:
            return existing, False

        folder = self._dir(paper_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.pdf").write_bytes(data)
        (folder / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), "utf-8")
        warnings = [
            f"Page {i}: little extractable text (figures, tables, or equations may be missing)."
            for i, text in enumerate(pages, start=1)
            if len(text) < LOW_TEXT_CHARS
        ]
        paper = Paper(
            paper_id=paper_id,
            filename=Path(filename).name[:200],
            title=self._guess_title(meta_title, pages[0]),
            page_count=len(pages),
            status="indexing",
            extraction_warnings=warnings,
        )
        self._write_meta(paper)
        try:
            self._index(paper_id, pages)
        except Exception:
            self.collection.delete(where={"paper_id": paper_id})
            paper.status = "failed"
            self._write_meta(paper)
            raise
        paper.status = "ready"
        paper.embedding_model = self.embedding_model
        self._write_meta(paper)
        return paper, existing is None

    def _index(self, paper_id: str, pages: list[str]) -> None:
        # Clean up any earlier incomplete attempt; chunk IDs are deterministic anyway.
        """Split the pages into chunks, embed them and store them in Chroma."""
        self.collection.delete(where={"paper_id": paper_id})
        chunks = [
            c
            for page_no, text in enumerate(pages, start=1)
            for c in chunk_page(paper_id, page_no, text, self.settings.chunk_chars, self.settings.chunk_overlap)
        ]
        batch = 64
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            self.embedding_requests += 1
            vectors = self.embeddings.embed_documents([c.text for c in part])
            self.collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=vectors,
                documents=[c.text for c in part],
                metadatas=[{"paper_id": c.paper_id, "pdf_page": c.pdf_page, "start": c.start} for c in part],
            )

    def ensure_indexed(self, paper_id: str) -> Paper:
        """Re-index a stored paper if it was indexed with a different embedding model."""
        paper = self.get_paper(paper_id)
        if paper is None:
            raise KeyError(paper_id)
        if paper.status != "ready" or paper.embedding_model != self.embedding_model:
            self._index(paper_id, self.get_pages(paper_id))
            paper.status, paper.embedding_model = "ready", self.embedding_model
            self._write_meta(paper)
        return paper

    def delete(self, paper_id: str) -> None:
        """Remove a paper's chunks from Chroma and its files from disk."""
        self.collection.delete(where={"paper_id": paper_id})
        shutil.rmtree(self._dir(paper_id), ignore_errors=True)

    # ---------------------------------------------------------------- retrieval

    def search(self, paper_id: str, query: str, k: int) -> list[SearchHit]:
        """Vector search restricted to one paper by a Chroma metadata filter."""
        self.embedding_requests += 1
        vector = self.embeddings.embed_query(query)
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=k,
            where={"paper_id": paper_id},
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(SearchHit(cid, meta["paper_id"], int(meta["pdf_page"]), doc, float(dist)))
        return hits
