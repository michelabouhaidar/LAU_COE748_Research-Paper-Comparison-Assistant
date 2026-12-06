"""Construct long-lived provider clients and services, and validate user selections."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from .agents import Services
from .config import ENV_FILE, Settings
from .ingestion import PaperStore


class SetupError(RuntimeError):
    """Raised when the provider or API key is not configured correctly."""


def build_chat_model(settings: Settings):
    """One chat model shared by all agents; SDK auto-retries disabled (we count our own)."""
    if settings.llm_provider in ("google_genai", "google", "gemini"):
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise SetupError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.llm_model, max_retries=0, timeout=120)
    from langchain.chat_models import init_chat_model

    return init_chat_model(settings.llm_model, model_provider=settings.llm_provider, max_retries=0)


def build_embeddings(settings: Settings):
    """Create the embedding model used to index and search papers."""
    if settings.llm_provider in ("google_genai", "google", "gemini"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    from langchain.embeddings import init_embeddings

    return init_embeddings(settings.embedding_model, provider=settings.llm_provider)


def build_services(settings: Settings | None = None) -> Services:
    """Load .env and create the settings, paper store and chat model shared by the app."""
    load_dotenv(ENV_FILE)  # provider SDKs read their API key from the environment
    settings = settings or Settings()
    store = PaperStore(settings, build_embeddings(settings))
    return Services(settings=settings, store=store, llm=build_chat_model(settings))


def validate_selection(paper_ids: list[str], store: PaperStore, settings: Settings) -> list[str]:
    """Return problems with a paper selection: 2..MAX_PAPERS distinct ready papers."""
    problems = []
    if len(set(paper_ids)) != len(paper_ids):
        problems.append("The same paper is selected twice.")
    if len(paper_ids) < 2:
        problems.append("Select at least 2 papers.")
    if len(paper_ids) > settings.max_papers:
        problems.append(f"Select at most {settings.max_papers} papers (MAX_PAPERS).")
    for pid in paper_ids:
        paper = store.get_paper(pid)
        if paper is None or paper.status != "ready":
            problems.append(f"Paper {pid[:12]} is not ready.")
    return problems
