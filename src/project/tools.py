"""Tools T1-T3 and the dispatcher that enforces permissions and paper scope.

The model only ever sees tool *schemas*. Every call it requests is executed here by
`ToolDispatcher.execute`, which receives the calling role and the Analyst's assigned
paper from the graph node, never from model-generated arguments.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .ingestion import PaperStore
from .models import (
    EXPERIMENT_FIELDS,
    ConditionCheck,
    Evidence,
    Experiment,
    FieldResult,
)

Role = Literal["analyst", "comparator", "reviewer"]

# ------------------------------------------------------------------ argument schemas


class SearchPapersArgs(BaseModel):
    """Arguments of search_papers."""
    paper_id: str = Field(description="Alias of ONE paper to search, e.g. P1.")
    query: str = Field(min_length=2, description="What to look for in that paper.")
    k: int | None = Field(None, ge=1, le=8, description="Passages to return (1-8, default 4).")


class ReadSourcePageArgs(BaseModel):
    """Arguments of read_source_page."""
    paper_id: str = Field(description="Alias of the paper, e.g. P1.")
    pdf_page: int = Field(ge=1, description="1-based PDF page number.")


class CheckConditionsArgs(BaseModel):
    """Arguments of check_experiment_conditions."""
    left_experiment_id: str = Field(description="Experiment ID, e.g. P1-x1.")
    right_experiment_id: str = Field(description="Experiment ID from another paper, e.g. P2-x1.")


TOOL_SPECS: dict[str, tuple[type[BaseModel], str]] = {
    "search_papers": (
        SearchPapersArgs,
        "Semantic search inside ONE paper. Returns passages with evidence IDs (E1, E2, ...) "
        "and PDF page numbers. Call it once per paper and topic; you may request several "
        "calls in one response. An empty result does not prove the paper lacks the information.",
    ),
    "read_source_page": (
        ReadSourcePageArgs,
        "Return the full extracted text of one PDF page as evidence. Use it when a "
        "retrieved passage lacks surrounding context.",
    ),
    "check_experiment_conditions": (
        CheckConditionsArgs,
        "Deterministically compare the recorded conditions (model, dataset, split, metric, "
        "unit, baseline, evaluation setting, hardware) of two experiments. Call it before "
        "comparing any pair of quantitative results.",
    ),
}

TOOLS_BY_ROLE: dict[Role, tuple[str, ...]] = {
    "analyst": ("search_papers", "read_source_page"),
    "comparator": ("search_papers", "check_experiment_conditions"),
    "reviewer": ("search_papers", "read_source_page"),
}


def _not_called_directly(**_: Any) -> str:
    raise RuntimeError("Tools are executed by ToolDispatcher, not directly.")


def tool_definitions(role: Role) -> list[StructuredTool]:
    """LangChain tool objects to bind to the model for one role."""
    return [
        StructuredTool.from_function(
            func=_not_called_directly,
            name=name,
            description=TOOL_SPECS[name][1],
            args_schema=TOOL_SPECS[name][0],
        )
        for name in TOOLS_BY_ROLE[role]
    ]


# ------------------------------------------------------------------ T3 normalization

ALIASES = {
    "acc": "accuracy",
    "top1 accuracy": "top-1 accuracy",
    "top 1 accuracy": "top-1 accuracy",
    "f1 score": "f1",
    "f1-score": "f1",
    "f-measure": "f1",
    "bleu score": "bleu",
    "%": "percent",
    "percentage": "percent",
    "pct": "percent",
    "validation": "val",
    "dev": "val",
    "development": "val",
    "test set": "test",
}


def normalize_value(value: str | None) -> str | None:
    """Normalize a condition value for comparison; unknown values become None."""
    if value is None:
        return None
    v = re.sub(r"\s+", " ", value).strip().strip(".;,").lower()
    if not v or v in {"n/a", "na", "none", "unknown", "not reported", "not specified", "-"}:
        return None
    return ALIASES.get(v, v)


def compare_experiments(check_id: str, left: Experiment, right: Experiment) -> ConditionCheck:
    """Compare two experiments field by field and set the overall status."""
    fields: dict[str, FieldResult] = {}
    for name in EXPERIMENT_FIELDS:
        lv, rv = getattr(left, name), getattr(right, name)
        ln, rn = normalize_value(lv), normalize_value(rv)
        if ln is None or rn is None:
            outcome = "unknown"
        elif ln == rn:
            outcome = "match"
        else:
            outcome = "different"
        fields[name] = FieldResult(left=lv, right=rv, result=outcome)
    outcomes = {f.result for f in fields.values()}
    if "different" in outcomes:
        status = "mismatch"
    elif "unknown" in outcomes:
        status = "insufficient_information"
    else:
        status = "no_mismatch_detected"
    return ConditionCheck(
        check_id=check_id,
        left_experiment_id=left.experiment_id,
        right_experiment_id=right.experiment_id,
        fields=fields,
        status=status,
    )


# ------------------------------------------------------------------------ dispatcher


class ToolError(Exception):
    """A tool failure returned to the model as an error result."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolContext:
    """Per-agent-run context. Built by the node; working copies are returned as updates."""

    role: Role
    store: PaperStore
    settings: Settings
    aliases: dict[str, str]  # alias -> paper_id, for the selected papers
    assigned_paper_id: str | None = None  # Analyst only
    evidence: dict[str, Evidence] = field(default_factory=dict)
    experiments: dict[str, Experiment] = field(default_factory=dict)
    condition_checks: dict[str, ConditionCheck] = field(default_factory=dict)
    new_check_ids: list[str] = field(default_factory=list)
    returned_evidence_ids: set[str] = field(default_factory=set)
    tool_executions: int = 0

    @property
    def alias_of(self) -> dict[str, str]:
        """Map from paper ID to alias."""
        return {pid: alias for alias, pid in self.aliases.items()}


class ToolDispatcher:
    """Runs tool calls for one agent, enforcing its tools and paper scope."""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx

    # -- helpers -------------------------------------------------------------

    def _resolve_paper(self, ref: str) -> str:
        """Turn a paper alias into its ID and refuse papers outside the agent's scope."""
        ctx = self.ctx
        ref = ref.strip()
        paper_id = ctx.aliases.get(ref.upper(), ref if ref in ctx.aliases.values() else None)
        if paper_id is None:
            raise ToolError("unknown_paper", f"Unknown paper {ref!r}. Use one of {sorted(ctx.aliases)}.")
        if ctx.role == "analyst" and paper_id != ctx.assigned_paper_id:
            mine = ctx.alias_of[ctx.assigned_paper_id]
            raise ToolError(
                "out_of_scope",
                f"The Paper Analyst may only access its assigned paper {mine}.",
            )
        return paper_id

    def _register(self, paper_id: str, pdf_page: int, text: str, chunk_id: str | None, kind: str) -> Evidence:
        """Save a passage or page as evidence, reusing the ID if it was already returned."""
        for ev in self.ctx.evidence.values():
            if ev.paper_id == paper_id and ev.pdf_page == pdf_page and ev.chunk_id == chunk_id and ev.source_kind == kind:
                self.ctx.returned_evidence_ids.add(ev.evidence_id)
                return ev
        numbers = [int(e[1:]) for e in self.ctx.evidence if e[1:].isdigit()]
        evidence_id = f"E{max(numbers, default=0) + 1}"
        ev = Evidence(
            evidence_id=evidence_id,
            paper_id=paper_id,
            pdf_page=pdf_page,
            chunk_id=chunk_id,
            text=text,
            source_kind=kind,  # type: ignore[arg-type]
        )
        self.ctx.evidence[evidence_id] = ev
        self.ctx.returned_evidence_ids.add(evidence_id)
        return ev

    # -- tools ---------------------------------------------------------------

    def search_papers(self, args: SearchPapersArgs) -> dict:
        """Vector search inside one paper; each passage is saved as evidence."""
        paper_id = self._resolve_paper(args.paper_id)
        k = args.k or self.ctx.settings.retrieval_k
        hits = self.ctx.store.search(paper_id, args.query, k)
        alias = self.ctx.alias_of[paper_id]
        passages = []
        for hit in hits:
            ev = self._register(paper_id, hit.pdf_page, hit.text, hit.chunk_id, "chunk")
            passages.append(
                {
                    "evidence_id": ev.evidence_id,
                    "paper_id": alias,
                    "pdf_page": hit.pdf_page,
                    "distance": round(hit.distance, 4),
                    "text": hit.text,
                }
            )
        return {"passages": passages, "empty": not passages}

    def read_source_page(self, args: ReadSourcePageArgs) -> dict:
        """Return one full page as evidence, with a warning if it has little text."""
        paper_id = self._resolve_paper(args.paper_id)
        try:
            text = self.ctx.store.get_page_text(paper_id, args.pdf_page)
        except IndexError as exc:
            raise ToolError("invalid_page", str(exc)) from exc
        ev = self._register(paper_id, args.pdf_page, text, None, "page")
        data: dict[str, Any] = {
            "evidence_id": ev.evidence_id,
            "paper_id": self.ctx.alias_of[paper_id],
            "pdf_page": args.pdf_page,
            "text": text,
        }
        if len(text) < 200:
            data["warning"] = "Little extractable text on this page; figures or tables may be missing."
        return {"page": data}

    def check_experiment_conditions(self, args: CheckConditionsArgs) -> dict:
        """Compare the conditions of two recorded experiments."""
        exps = self.ctx.experiments
        for ref in (args.left_experiment_id, args.right_experiment_id):
            if ref not in exps:
                raise ToolError("unknown_experiment", f"Unknown experiment ID {ref!r}.")
        if args.left_experiment_id == args.right_experiment_id:
            raise ToolError("invalid_arguments", "Choose two different experiments.")
        check_id = f"K:{args.left_experiment_id}:{args.right_experiment_id}"
        check = compare_experiments(check_id, exps[args.left_experiment_id], exps[args.right_experiment_id])
        self.ctx.condition_checks[check_id] = check
        if check_id not in self.ctx.new_check_ids:
            self.ctx.new_check_ids.append(check_id)
        return {"check": check.model_dump()}

    # -- entry point ---------------------------------------------------------

    def execute(self, call: dict) -> ToolMessage:
        """Validate and run one model-requested tool call; never raises."""
        name, call_id = call.get("name", ""), call.get("id") or ""
        self.ctx.tool_executions += 1
        try:
            if name not in TOOL_SPECS:
                raise ToolError("unknown_tool", f"No tool named {name!r}.")
            if name not in TOOLS_BY_ROLE[self.ctx.role]:
                raise ToolError("permission_denied", f"The {self.ctx.role} may not call {name}.")
            schema = TOOL_SPECS[name][0]
            try:
                args = schema.model_validate(call.get("args") or {})
            except ValidationError as exc:
                raise ToolError("invalid_arguments", "; ".join(e["msg"] + f" ({'.'.join(map(str, e['loc']))})" for e in exc.errors())) from exc
            data = getattr(self, name)(args)
            envelope = {"ok": True, "data": data, "error_code": None, "message": "ok"}
            status = "success"
        except ToolError as exc:
            envelope = {"ok": False, "data": None, "error_code": exc.code, "message": exc.message}
            status = "error"
        except Exception as exc:  # noqa: BLE001 - tool failures go back to the agent
            envelope = {"ok": False, "data": None, "error_code": "tool_failure", "message": type(exc).__name__}
            status = "error"
        return ToolMessage(
            content=json.dumps(envelope, ensure_ascii=False),
            tool_call_id=call_id,
            name=name,
            status=status,
        )
