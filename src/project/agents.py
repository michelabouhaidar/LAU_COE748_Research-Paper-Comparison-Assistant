"""Shared bounded agent loop, call budget, and the three agent roles.

Each role = its own SystemMessage + task message + tool set + output schema.
Code validates every structured output and assembles stored records; the model
never assigns IDs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from .config import Settings
from .ingestion import PaperStore
from .logging_utils import EventLog, message_text, redact
from .models import (
    AnalysisDraft,
    Claim,
    Comparison,
    ComparisonDraft,
    ComparisonState,
    ConditionCheck,
    Evidence,
    Experiment,
    PaperAnalysis,
    ReviewDraft,
    ReviewIssue,
    ReviewResult,
)
from .tools import Role, ToolContext, ToolDispatcher, tool_definitions

PROMPT_DIR = Path(__file__).parent / "prompts"
ROLE_LABEL = {"analyst": "Paper Analyst", "comparator": "Comparison Analyst", "reviewer": "Evidence Reviewer"}


def load_prompt(role: Role) -> str:
    """Read the system prompt of one agent role from the prompts folder."""
    return (PROMPT_DIR / f"{role}.md").read_text("utf-8")


# ----------------------------------------------------------------------- services


@dataclass
class Services:
    """Long-lived objects shared by all nodes; never stored in graph state."""

    settings: Settings
    store: PaperStore
    llm: Any  # a LangChain chat model
    retry_backoff_s: float = 2.0
    sleep: Callable[[float], None] = time.sleep


# ------------------------------------------------------------------------- budget


class BudgetExhausted(Exception):
    """Raised when a model call would exceed the per-question call budget."""


class AgentFailure(Exception):
    """An agent run that ended without a valid structured output."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass
class CallBudget:
    """Counts model calls for one question against the configured limit."""
    used: int
    limit: int

    def spend(self) -> None:
        """Count one model request. Called BEFORE the request is sent."""
        if self.used >= self.limit:
            raise BudgetExhausted(f"LLM call budget of {self.limit} exhausted")
        self.used += 1

    @property
    def remaining(self) -> int:
        """Model calls still allowed for this question."""
        return self.limit - self.used


_TRANSIENT_MARKERS = (
    "429", "500", "502", "503", "504", "rate limit", "ratelimit", "quota", "resource exhausted",
    "resourceexhausted", "unavailable", "overloaded", "timeout", "timed out", "deadline",
    "connection", "temporarily",
)


def is_transient(exc: Exception) -> bool:
    """Return True for provider errors worth retrying (rate limits, timeouts, overload)."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(m in text for m in _TRANSIENT_MARKERS)


def call_model(fn: Callable[[], Any], services: Services, budget: CallBudget, log: EventLog, agent: str) -> Any:
    """Invoke the provider with counted, bounded retries for transient errors."""
    retries = services.settings.transient_retries
    for attempt in range(retries + 1):
        budget.spend()
        try:
            return fn()
        except BudgetExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            msg = redact(f"{type(exc).__name__}: {exc}")[:300]
            if is_transient(exc) and attempt < retries:
                log.error("transient provider error, retrying", agent, error=msg, attempt=attempt + 1)
                services.sleep(services.retry_backoff_s * (attempt + 1))
                continue
            raise AgentFailure("provider_error", msg) from exc
    raise AgentFailure("provider_error", "retries exhausted")  # pragma: no cover


# ---------------------------------------------------------------- the shared loop


@dataclass
class AgentRun:
    """Result of one agent run: the assembled output, its messages and any error."""
    output: Any | None = None  # assembled record (or a tuple, role-specific)
    messages: list[BaseMessage] = field(default_factory=list)
    error: str | None = None


Assembler = Callable[[BaseModel], tuple[Any, list[str]]]


def run_agent(
    role: Role,
    task: str,
    schema: type[BaseModel],
    assemble: Assembler,
    ctx: ToolContext,
    services: Services,
    budget: CallBudget,
    log: EventLog,
    agent_label: str | None = None,
) -> AgentRun:
    """Tool loop (<= MAX_TOOL_ROUNDS) -> structured output -> validation (+1 retry)."""
    agent = agent_label or ROLE_LABEL[role]
    settings = services.settings
    dispatcher = ToolDispatcher(ctx)
    messages: list[BaseMessage] = [SystemMessage(load_prompt(role)), HumanMessage(task)]
    for m in messages:
        log.message(agent, m)
    run = AgentRun(messages=messages)

    try:
        model_with_tools = services.llm.bind_tools(tool_definitions(role))
        for _round in range(settings.max_tool_rounds):
            reply: AIMessage = call_model(lambda: model_with_tools.invoke(messages), services, budget, log, agent)
            messages.append(reply)
            log.message(agent, reply)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:  # execute EVERY requested call
                tool_msg = dispatcher.execute(call)
                messages.append(tool_msg)
                log.message(agent, tool_msg)

        structured = services.llm.with_structured_output(schema, include_raw=True)
        request = HumanMessage(
            f"Now return your final result as a `{schema.__name__}` object. "
            "Cite only evidence IDs that tools returned in this conversation or that were given in the task; "
            "never invent IDs."
        )
        messages.append(request)
        log.message(agent, request)
        for attempt in range(2):  # first try + one retry with validation feedback
            result = call_model(lambda: structured.invoke(messages), services, budget, log, agent)
            parsed, raw, perr = result.get("parsed"), result.get("raw"), result.get("parsing_error")
            if raw is not None:
                log.message(agent, raw)
            if parsed is None:
                errors = [f"Output could not be parsed as {schema.__name__}: {str(perr)[:300]}"]
            else:
                if isinstance(parsed, dict):
                    parsed = schema.model_validate(parsed)
                record, errors = assemble(parsed)
                log.structured(agent, schema.__name__, parsed.model_dump(), errors)
                if not errors:
                    run.output = record
                    return run
            if attempt == 0:
                feedback = HumanMessage(
                    "Your output was invalid. Fix these problems and return the complete corrected "
                    f"`{schema.__name__}`:\n- " + "\n- ".join(errors[:25])
                )
                messages.append(feedback)
                log.message(agent, feedback)
        run.error = f"invalid structured output after retry: {'; '.join(errors[:5])}"
    except BudgetExhausted as exc:
        run.error = f"budget_exhausted: {exc}"
    except AgentFailure as exc:
        run.error = f"{exc.kind}: {exc.detail}"
    if run.error:
        log.error("agent failed", agent, error=run.error)
    return run


# ------------------------------------------------------------- context rendering


def _trim(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def conversation_context(state: ComparisonState, turns: int = 4) -> str:
    """Recent user questions and released answers, for follow-up questions."""
    history = state.conversation[:-1] if state.conversation else []  # exclude current question
    if not history:
        return ""
    lines = []
    for msg in history[-turns:]:
        who = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{who}: {_trim(message_text(msg), 700)}")
    return "Earlier in this conversation (context only):\n" + "\n".join(lines) + "\n\n"


def render_claim(claim: Claim, alias_of: dict[str, str]) -> str:
    """Format a claim as one line of agent context, with paper aliases and evidence IDs."""
    papers = ",".join(alias_of.get(p, p) for p in claim.paper_ids)
    return (
        f"- {claim.claim_id} [{claim.dimension}] ({claim.kind}; {papers}) {claim.text} "
        f"{{{', '.join(claim.evidence_ids)}}}"
    )


def render_experiment(exp: Experiment) -> str:
    """Format a recorded experiment and its known conditions as one line."""
    parts = [
        f"{k}={getattr(exp, k)}"
        for k in ("model", "dataset", "split", "metric", "unit", "baseline", "evaluation_setting", "hardware")
        if getattr(exp, k)
    ]
    return f"- {exp.experiment_id}: {'; '.join(parts)}; result={exp.result_text} {{{', '.join(exp.evidence_ids)}}}"


def render_evidence(ev: Evidence, alias_of: dict[str, str], n: int) -> str:
    """Format an evidence item as one line, with its paper alias, page and trimmed text."""
    return f"- {ev.evidence_id} [{alias_of.get(ev.paper_id, '?')} p.{ev.pdf_page}]: {_trim(ev.text, n)}"


def render_issue(issue: ReviewIssue, alias_of: dict[str, str]) -> str:
    """Format a reviewer issue as one line for a repair task."""
    where = ", ".join(x for x in (issue.claim_id, alias_of.get(issue.paper_id or "", "")) if x)
    return f"- ({issue.severity}) {where}: {issue.explanation} -> {issue.requested_action}"


# --------------------------------------------------------------- A1 Paper Analyst


def _match_dimension(value: str, dimensions: list[str]) -> str | None:
    v = value.strip().lower()
    for d in dimensions:
        if v == d.lower() or v.replace("_", " ") == d.lower():
            return d
    for d in dimensions:  # lenient prefix match, e.g. "method" -> "methodology"
        if d.lower().startswith(v) or v.startswith(d.lower()):
            return d
    return None


def assemble_analysis(
    draft: AnalysisDraft,
    *,
    paper_id: str,
    alias: str,
    revision: int,
    evidence: dict[str, Evidence],
    dimensions: list[str],
    stored_warnings: list[str],
) -> tuple[PaperAnalysis | None, list[str]]:
    """Validate a Paper Analyst draft and turn it into a stored PaperAnalysis.

    Assigns claim and experiment IDs, checks that every cited evidence ID exists and
    belongs to this paper, and returns the analysis (or None) with the list of errors.
    """
    errors: list[str] = []
    prefix = alias if revision == 0 else f"{alias}r{revision}"

    def check_ev(ids: list[str], where: str) -> None:
        if not ids:
            errors.append(f"{where}: cites no evidence.")
        for eid in ids:
            ev = evidence.get(eid)
            if ev is None:
                errors.append(f"{where}: unknown evidence ID {eid!r}.")
            elif ev.paper_id != paper_id:
                errors.append(f"{where}: evidence {eid} belongs to another paper.")

    claims: list[Claim] = []
    for i, c in enumerate(draft.claims, start=1):
        dim = _match_dimension(c.dimension, dimensions)
        if dim is None:
            errors.append(f"claims[{i - 1}]: dimension {c.dimension!r} is not one of {dimensions}.")
        check_ev(c.evidence_ids, f"claims[{i - 1}]")
        claims.append(
            Claim(
                claim_id=f"{prefix}-c{i}",
                dimension=dim or c.dimension,
                text=c.text.strip(),
                paper_ids=[paper_id],
                evidence_ids=list(dict.fromkeys(c.evidence_ids)),
                kind=c.kind,
            )
        )
    experiments: list[Experiment] = []
    for i, x in enumerate(draft.experiments, start=1):
        check_ev(x.evidence_ids, f"experiments[{i - 1}]")
        experiments.append(Experiment(experiment_id=f"{prefix}-x{i}", paper_id=paper_id, **x.model_dump()))
    if not claims:
        errors.append("The analysis contains no claims.")
    if errors:
        return None, errors
    covered = {c.dimension for c in claims}
    missing = list(dict.fromkeys([*(m for m in draft.missing_dimensions), *(d for d in dimensions if d not in covered)]))
    return (
        PaperAnalysis(
            paper_id=paper_id,
            claims=claims,
            experiments=experiments,
            missing_dimensions=missing,
            extraction_warnings=list(dict.fromkeys([*draft.extraction_warnings, *stored_warnings[:5]])),
        ),
        [],
    )


def analyst_task(state: ComparisonState, paper_id: str, alias: str, services: Services, issues: list[ReviewIssue]) -> str:
    """Build the task message for the Paper Analyst, including the reviewer's issues on a repair."""
    paper = services.store.get_paper(paper_id)
    title = paper.title if paper else "unknown title"
    pages = paper.page_count if paper else "?"
    alias_of = {pid: a for a, pid in _aliases(state).items()}
    text = (
        conversation_context(state)
        + f"Research question: {state.question}\n"
        + f"Dimensions to cover: {', '.join(state.dimensions)}\n"
        + f"Your assigned paper: {alias} - \"{title}\" ({pages} PDF pages). Use paper_id=\"{alias}\" in tool calls.\n"
    )
    if issues:
        old = state.analyses.get(paper_id)
        text += "\nThis is a REPAIR. The Evidence Reviewer raised these issues about this paper:\n"
        text += "\n".join(render_issue(i, alias_of) for i in issues) + "\n"
        if old:
            text += "Your previous claims were:\n" + "\n".join(render_claim(c, alias_of) for c in old.claims) + "\n"
        text += "Search for better evidence, then return a complete new analysis.\n"
    text += "\nStart by requesting searches for every dimension (several calls in one response)."
    return text


def _aliases(state: ComparisonState) -> dict[str, str]:
    from .models import paper_aliases

    return paper_aliases(state.selected_paper_ids)


def run_analyst(
    state: ComparisonState,
    paper_id: str,
    services: Services,
    budget: CallBudget,
    log: EventLog,
    evidence: dict[str, Evidence],
    issues: list[ReviewIssue],
) -> tuple[AgentRun, ToolContext]:
    """Run the Paper Analyst on one paper and return the run with its tool context."""
    aliases = _aliases(state)
    alias = {pid: a for a, pid in aliases.items()}[paper_id]
    ctx = ToolContext(
        role="analyst",
        store=services.store,
        settings=services.settings,
        aliases=aliases,
        assigned_paper_id=paper_id,
        evidence=evidence,
    )
    paper = services.store.get_paper(paper_id)

    def assemble(draft: AnalysisDraft):
        return assemble_analysis(
            draft,
            paper_id=paper_id,
            alias=alias,
            revision=state.revision_count,
            evidence=ctx.evidence,
            dimensions=state.dimensions,
            stored_warnings=paper.extraction_warnings if paper else [],
        )

    task = analyst_task(state, paper_id, alias, services, issues)
    return run_agent("analyst", task, AnalysisDraft, assemble, ctx, services, budget, log, f"Paper Analyst ({alias})"), ctx


# ---------------------------------------------------------- A2 Comparison Analyst


def assemble_comparison(
    draft: ComparisonDraft,
    *,
    question: str,
    aliases: dict[str, str],
    analyses: dict[str, PaperAnalysis],
    evidence: dict[str, Evidence],
    check_ids: list[str],
    revision: int,
) -> tuple[Comparison | None, list[str]]:
    """Validate a Comparison Analyst draft and turn it into a stored Comparison.

    Resolves paper aliases, checks that matrix cells use existing claims of the right paper,
    and that each cross-paper claim cites evidence from every paper it mentions.
    """
    errors: list[str] = []
    compared = [pid for pid in aliases.values() if pid in analyses]
    claim_owner = {c.claim_id: pid for pid in compared for c in analyses[pid].claims}

    def resolve(ref: str) -> str | None:
        pid = aliases.get(ref.strip().upper())
        return pid if pid in compared else None

    matrix: dict[str, dict[str, list[str]]] = {}
    for i, cell in enumerate(draft.matrix):
        pid = resolve(cell.paper_id)
        if pid is None:
            errors.append(f"matrix[{i}]: unknown or unavailable paper {cell.paper_id!r}.")
            continue
        for cid in cell.claim_ids:
            owner = claim_owner.get(cid)
            if owner is None:
                errors.append(f"matrix[{i}]: unknown claim ID {cid!r}.")
            elif owner != pid:
                errors.append(f"matrix[{i}]: claim {cid} does not belong to paper {cell.paper_id}.")
        row = matrix.setdefault(cell.dimension.strip(), {})
        row[pid] = list(dict.fromkeys([*row.get(pid, []), *cell.claim_ids]))

    prefix = "X" if revision == 0 else f"Xr{revision}"
    cross: list[Claim] = []
    for i, c in enumerate(draft.cross_claims, start=1):
        where = f"cross_claims[{i - 1}]"
        pids = [resolve(a) for a in c.paper_ids]
        if None in pids:
            errors.append(f"{where}: unknown or unavailable paper in {c.paper_ids}.")
            continue
        pids = list(dict.fromkeys(pids))  # type: ignore[arg-type]
        if len(pids) < 2:
            errors.append(f"{where}: a cross-paper claim must involve at least two papers.")
        cited_papers = set()
        for eid in c.evidence_ids:
            ev = evidence.get(eid)
            if ev is None:
                errors.append(f"{where}: unknown evidence ID {eid!r}.")
            elif ev.paper_id not in pids:
                errors.append(f"{where}: evidence {eid} is from a paper the claim does not list.")
            else:
                cited_papers.add(ev.paper_id)
        alias_of = {pid: a for a, pid in aliases.items()}
        for pid in pids:
            if pid not in cited_papers:
                errors.append(f"{where}: no evidence cited from paper {alias_of[pid]}.")
        cross.append(
            Claim(
                claim_id=f"{prefix}-c{i}",
                dimension=c.dimension.strip(),
                text=c.text.strip(),
                paper_ids=pids,  # type: ignore[arg-type]
                evidence_ids=list(dict.fromkeys(c.evidence_ids)),
                kind=c.kind,
            )
        )
    if not matrix and not cross:
        errors.append("The comparison has neither matrix cells nor cross-paper claims.")
    if errors:
        return None, errors
    return (
        Comparison(
            question=question,
            paper_ids=compared,
            matrix=matrix,
            cross_claims=cross,
            condition_check_ids=list(check_ids),
            unresolved=draft.unresolved,
        ),
        [],
    )


def comparator_task(state: ComparisonState, aliases: dict[str, str], services: Services) -> str:
    """Build the task message for the Comparison Analyst from the analyses and cited evidence."""
    alias_of = {pid: a for a, pid in aliases.items()}
    lines = [conversation_context(state) + f"Research question: {state.question}",
             f"Dimensions: {', '.join(state.dimensions)}", "", "Papers:"]
    for alias, pid in aliases.items():
        paper = services.store.get_paper(pid)
        status = "analysis available" if pid in state.analyses else "UNAVAILABLE (no valid analysis)"
        lines.append(f"- {alias}: \"{paper.title if paper else pid[:12]}\" - {status}")
    cited: set[str] = set()
    for alias, pid in aliases.items():
        analysis = state.analyses.get(pid)
        if not analysis:
            continue
        lines += ["", f"## {alias} claims"] + [render_claim(c, alias_of) for c in analysis.claims]
        if analysis.experiments:
            lines += [f"## {alias} experiments"] + [render_experiment(x) for x in analysis.experiments]
        if analysis.missing_dimensions:
            lines.append(f"Missing support for: {', '.join(analysis.missing_dimensions)}")
        for c in analysis.claims:
            cited.update(c.evidence_ids)
        for x in analysis.experiments:
            cited.update(x.evidence_ids)
    lines += ["", "## Cited evidence (excerpts)"]
    lines += [render_evidence(state.evidence[e], alias_of, 300) for e in sorted(cited, key=_ev_key) if e in state.evidence]
    if state.review is not None and state.review.issues:
        lines += ["", "This is a REPAIR. The Evidence Reviewer raised these issues on the previous draft:"]
        lines += [render_issue(i, alias_of) for i in state.review.issues]
    lines += ["", "Build the matrix and the cross-paper claims for the question. Check experiment conditions before comparing numbers."]
    return "\n".join(lines)


def _ev_key(eid: str) -> tuple[int, str]:
    return (int(eid[1:]) if eid[1:].isdigit() else 10**9, eid)


def run_comparator(
    state: ComparisonState,
    services: Services,
    budget: CallBudget,
    log: EventLog,
    evidence: dict[str, Evidence],
    condition_checks: dict[str, ConditionCheck],
) -> tuple[AgentRun, ToolContext]:
    """Run the Comparison Analyst and return the run with its tool context."""
    aliases = _aliases(state)
    experiments = {x.experiment_id: x for a in state.analyses.values() for x in a.experiments}
    ctx = ToolContext(
        role="comparator",
        store=services.store,
        settings=services.settings,
        aliases=aliases,
        evidence=evidence,
        experiments=experiments,
        condition_checks=condition_checks,
    )

    def assemble(draft: ComparisonDraft):
        return assemble_comparison(
            draft,
            question=state.question,
            aliases=aliases,
            analyses=state.analyses,
            evidence=ctx.evidence,
            check_ids=ctx.new_check_ids,
            revision=state.revision_count,
        )

    task = comparator_task(state, aliases, services)
    return run_agent("comparator", task, ComparisonDraft, assemble, ctx, services, budget, log), ctx


# ----------------------------------------------------------- A3 Evidence Reviewer


def draft_claims(draft: Comparison, analyses: dict[str, PaperAnalysis]) -> list[Claim]:
    """All claims under review: the compared analyses' claims plus cross-paper claims."""
    claims = [c for pid in draft.paper_ids if pid in analyses for c in analyses[pid].claims]
    return claims + list(draft.cross_claims)


MISSING_REASON = "Not accepted by the reviewer; the reviewer gave no reason (issue added by code)."


def assemble_review(
    draft: ReviewDraft,
    *,
    claim_ids: set[str],
    claims: dict[str, Claim],
    aliases: dict[str, str],
    fill_missing_issues: bool = False,
) -> tuple[ReviewResult | None, list[str]]:
    """Validate a review. With fill_missing_issues (used on the retry), claims the reviewer
    withheld without an issue get a code-written blocking issue instead of failing the review:
    the rejection itself is kept and routed for repair."""
    errors: list[str] = []
    for cid in draft.accepted_claim_ids:
        if cid not in claim_ids:
            errors.append(f"accepted_claim_ids: {cid!r} is not a claim in the draft.")
    issues: list[ReviewIssue] = []
    for i, iss in enumerate(draft.issues):
        if iss.claim_id and iss.claim_id not in claim_ids:
            errors.append(f"issues[{i}]: unknown claim ID {iss.claim_id!r}.")
        pid = None
        if iss.paper_id:
            pid = aliases.get(iss.paper_id.strip().upper())
            if pid is None:
                errors.append(f"issues[{i}]: unknown paper {iss.paper_id!r}.")
        issues.append(
            ReviewIssue(
                claim_id=iss.claim_id,
                paper_id=pid,
                severity=iss.severity,
                explanation=iss.explanation,
                requested_action=iss.requested_action,
            )
        )
    unaccepted = claim_ids - set(draft.accepted_claim_ids)
    explained = {i.claim_id for i in draft.issues if i.claim_id}
    unexplained = sorted(unaccepted - explained)
    verdict = draft.verdict
    if unexplained and fill_missing_issues:
        issues += [ReviewIssue(claim_id=cid, explanation=MISSING_REASON, requested_action="Re-check this claim against the source.")
                   for cid in unexplained]
        unexplained = []
        if verdict == "pass":
            verdict = "needs_revision"
    if unexplained:
        errors.append(
            f"Claims {', '.join(unexplained)} are not accepted, but no issue explains why. "
            "Either accept them or add one issue per claim."
        )
    if verdict != "pass" and not issues:
        errors.append(f"Verdict {verdict!r} needs at least one issue describing what to fix.")
    if errors:
        return None, errors
    return (
        ReviewResult(
            verdict=verdict,
            issues=issues,
            accepted_claim_ids=list(dict.fromkeys(draft.accepted_claim_ids)),
        ),
        [],
    )


def reviewer_task(state: ComparisonState, aliases: dict[str, str]) -> str:
    """Build the task message for the Evidence Reviewer: claims, experiments, checks and evidence."""
    alias_of = {pid: a for a, pid in aliases.items()}
    draft = state.draft
    assert draft is not None
    claims = draft_claims(draft, state.analyses)
    lines = [f"Research question: {state.question}", "", "## Claims to review"]
    lines += [render_claim(c, alias_of) for c in claims]
    exps = [x for pid in draft.paper_ids if pid in state.analyses for x in state.analyses[pid].experiments]
    if exps:
        lines += ["", "## Recorded experiments"] + [render_experiment(x) for x in exps]
    if draft.condition_check_ids:
        lines += ["", "## Experiment condition checks (deterministic)"]
        for cid in draft.condition_check_ids:
            chk = state.condition_checks.get(cid)
            if chk:
                diffs = [f"{k}: {v.left!r} vs {v.right!r} ({v.result})" for k, v in chk.fields.items() if v.result != "match"]
                lines.append(f"- {chk.left_experiment_id} vs {chk.right_experiment_id}: {chk.status}; " + "; ".join(diffs))
    matrix_lines = [
        f"- {dim} / {alias_of.get(pid, pid)}: {', '.join(ids)}" for dim, row in draft.matrix.items() for pid, ids in row.items()
    ]
    if matrix_lines:
        lines += ["", "## Matrix placement"] + matrix_lines
    cited = {e for c in claims for e in c.evidence_ids}
    lines += ["", "## Cited evidence"]
    lines += [render_evidence(state.evidence[e], alias_of, 1800) for e in sorted(cited, key=_ev_key) if e in state.evidence]
    lines += ["", f"Total claims: {len(claims)}. Review every one of them."]
    return "\n".join(lines)


def run_reviewer(
    state: ComparisonState, services: Services, budget: CallBudget, log: EventLog, evidence: dict[str, Evidence]
) -> tuple[AgentRun, ToolContext]:
    """Run the Evidence Reviewer on the current draft.

    On the retry, a rejected claim that still has no issue gets a blocking issue written
    by code, so the rejection is kept and repaired.
    """
    aliases = _aliases(state)
    assert state.draft is not None
    claims = {c.claim_id: c for c in draft_claims(state.draft, state.analyses)}
    ctx = ToolContext(role="reviewer", store=services.store, settings=services.settings, aliases=aliases, evidence=evidence)

    attempts = {"n": 0}

    def assemble(draft: ReviewDraft):
        # First output: strict, so the reviewer is asked to explain each rejection.
        # Retry: a rejection that is still unexplained is kept, with a code-written issue.
        attempts["n"] += 1
        retry = attempts["n"] > 1
        result, errors = assemble_review(draft, claim_ids=set(claims), claims=claims, aliases=aliases,
                                         fill_missing_issues=retry)
        if retry and result is not None:
            filled = [i.claim_id for i in result.issues if i.explanation == MISSING_REASON]
            if filled:
                log.info("review issues added by code", "Evidence Reviewer", claim_ids=filled)
        return result, errors

    task = reviewer_task(state, aliases)
    return run_agent("reviewer", task, ReviewDraft, assemble, ctx, services, budget, log), ctx


def dump(obj: Any) -> str:
    """Serialize an object to JSON for logging, converting unknown types to strings."""
    return json.dumps(obj, default=str, ensure_ascii=False)
