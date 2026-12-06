"""Pydantic records, LLM-facing draft schemas, and graph state."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field

ClaimKind = Literal["reported", "interpretation"]
FieldOutcome = Literal["match", "different", "unknown"]
CheckStatus = Literal["mismatch", "insufficient_information", "no_mismatch_detected"]
Verdict = Literal["pass", "needs_evidence", "needs_revision"]
RunStatus = Literal["running", "completed", "partial", "failed"]

EXPERIMENT_FIELDS = (
    "model",
    "dataset",
    "split",
    "metric",
    "unit",
    "baseline",
    "evaluation_setting",
    "hardware",
)


# --------------------------------------------------------------------------- records


class Paper(BaseModel):
    """Metadata of an uploaded paper."""
    paper_id: str
    filename: str
    title: str | None = None
    page_count: int
    status: Literal["ready", "indexing", "failed"] = "indexing"
    embedding_model: str | None = None
    extraction_warnings: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """A passage or page returned by a tool, citable by its evidence ID."""
    evidence_id: str
    paper_id: str
    pdf_page: int = Field(ge=1)
    chunk_id: str | None = None
    text: str
    source_kind: Literal["chunk", "page"] = "chunk"


class Claim(BaseModel):
    """A stored claim with its dimension, papers and cited evidence."""
    claim_id: str
    dimension: str
    text: str
    paper_ids: list[str]
    evidence_ids: list[str]
    kind: ClaimKind = "reported"


class Experiment(BaseModel):
    """A stored experiment and the conditions it was run under."""
    experiment_id: str
    paper_id: str
    model: str | None = None
    dataset: str | None = None
    split: str | None = None
    metric: str | None = None
    unit: str | None = None
    baseline: str | None = None
    evaluation_setting: str | None = None
    hardware: str | None = None
    result_text: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class PaperAnalysis(BaseModel):
    """The validated analysis of one paper."""
    paper_id: str
    claims: list[Claim] = Field(default_factory=list)
    experiments: list[Experiment] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)


class FieldResult(BaseModel):
    """Outcome of comparing one condition field of two experiments."""
    left: str | None = None
    right: str | None = None
    result: FieldOutcome


class ConditionCheck(BaseModel):
    """Result of comparing the conditions of two experiments."""
    check_id: str
    left_experiment_id: str
    right_experiment_id: str
    fields: dict[str, FieldResult]
    status: CheckStatus


class Comparison(BaseModel):
    """The validated cross-paper comparison: matrix, cross-paper claims and checks."""
    question: str
    paper_ids: list[str]
    # dimension -> paper_id -> claim IDs (individual-paper claims only)
    matrix: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    cross_claims: list[Claim] = Field(default_factory=list)
    condition_check_ids: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class ReviewIssue(BaseModel):
    """A problem the reviewer found with a claim or paper."""
    claim_id: str | None = None
    paper_id: str | None = None
    severity: Literal["blocking", "warning"] = "blocking"
    explanation: str
    requested_action: str = ""


class ReviewResult(BaseModel):
    """The validated review: verdict, issues and accepted claim IDs."""
    verdict: Verdict
    issues: list[ReviewIssue] = Field(default_factory=list)
    accepted_claim_ids: list[str] = Field(default_factory=list)


class ReviewedSnapshot(BaseModel):
    """The last reviewed draft with everything it refers to, used for the report."""
    draft: Comparison
    review: ReviewResult
    analyses: dict[str, PaperAnalysis] = Field(default_factory=dict)
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    condition_checks: dict[str, ConditionCheck] = Field(default_factory=dict)


# ------------------------------------------------------- LLM-facing draft schemas
# Lists instead of dicts; no stored IDs. Papers are addressed by their short alias
# (P1, P2, ...); code maps aliases back to paper IDs.


class ClaimDraft(BaseModel):
    """One factual statement about the paper, supported by cited evidence."""

    dimension: str = Field(description="One of the requested comparison dimensions.")
    text: str = Field(description="The claim, in your own words, faithful to the evidence.")
    evidence_ids: list[str] = Field(description="Evidence IDs (e.g. E3) returned by tools.")
    kind: ClaimKind = Field(
        description="'reported' if the paper states it; 'interpretation' if it is your inference."
    )


class ExperimentDraft(BaseModel):
    """One experimental context: one model on one dataset/split with one metric."""

    model: str | None = None
    dataset: str | None = None
    split: str | None = None
    metric: str | None = None
    unit: str | None = None
    baseline: str | None = None
    evaluation_setting: str | None = None
    hardware: str | None = None
    result_text: str | None = Field(None, description="The reported result, with its unit.")
    evidence_ids: list[str] = Field(default_factory=list)


class AnalysisDraft(BaseModel):
    """Analysis of one paper."""

    claims: list[ClaimDraft] = Field(default_factory=list)
    experiments: list[ExperimentDraft] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(
        default_factory=list, description="Dimensions for which no supporting evidence was found."
    )
    extraction_warnings: list[str] = Field(default_factory=list)


class MatrixCellDraft(BaseModel):
    """One cell of the comparison matrix: the claims of one paper for one dimension."""
    dimension: str
    paper_id: str = Field(description="Paper alias, e.g. P1.")
    claim_ids: list[str] = Field(description="Existing claim IDs of that paper.")


class CrossClaimDraft(BaseModel):
    """A statement relating two or more papers."""

    dimension: str
    text: str
    paper_ids: list[str] = Field(description="Aliases of every paper the claim is about.")
    evidence_ids: list[str] = Field(description="Evidence IDs from every paper involved.")
    kind: ClaimKind = "interpretation"


class ComparisonDraft(BaseModel):
    """Cross-paper comparison."""

    matrix: list[MatrixCellDraft] = Field(default_factory=list)
    cross_claims: list[CrossClaimDraft] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class ReviewIssueDraft(BaseModel):
    """A problem found with one claim or paper."""
    claim_id: str | None = None
    paper_id: str | None = Field(None, description="Paper alias, e.g. P1.")
    severity: Literal["blocking", "warning"] = "blocking"
    explanation: str
    requested_action: str = ""


class ReviewDraft(BaseModel):
    """Evidence review of the full draft."""

    verdict: Verdict
    issues: list[ReviewIssueDraft] = Field(default_factory=list)
    accepted_claim_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------- graph state


class ComparisonState(BaseModel):
    """Graph state for one conversation thread, saved at every checkpoint."""
    thread_id: str = ""
    run_id: str = ""
    question: str = ""

    selected_paper_ids: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)

    conversation: list[AnyMessage] = Field(default_factory=list)
    is_follow_up: bool = False
    # Adds one deliberately unsupported claim on the first pass so the reviewer's
    # repair route runs.
    fault_injection: bool = False

    analyses: dict[str, PaperAnalysis] = Field(default_factory=dict)
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    condition_checks: dict[str, ConditionCheck] = Field(default_factory=dict)

    draft: Comparison | None = None
    review: ReviewResult | None = None
    last_reviewed: ReviewedSnapshot | None = None

    repair_targets: list[str] = Field(default_factory=list)
    unavailable_paper_ids: list[str] = Field(default_factory=list)
    next_action: Literal["analyze", "compare", "finalize"] | None = None

    revision_count: int = 0
    llm_calls: int = 0

    status: RunStatus = "running"
    final_report: str | None = None
    errors: list[str] = Field(default_factory=list)


def paper_aliases(paper_ids: list[str]) -> dict[str, str]:
    """Deterministic short aliases (P1..Pn) for the selected papers, alias -> paper_id."""
    return {f"P{i}": pid for i, pid in enumerate(paper_ids, start=1)}
