"""LangGraph workflow: nodes, gates, review routing, and checkpointing."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agents import (
    CallBudget,
    Services,
    run_analyst,
    run_comparator,
    run_reviewer,
)
from .logging_utils import EventLog, summarize_value
from .models import Claim, ComparisonState, ReviewedSnapshot, ReviewIssue, paper_aliases
from .reporting import answer_summary, reference_problems, render_report, trusted_pass

# Upper bound for one agent run: MAX_TOOL_ROUNDS tool rounds + 1 structured call.


def _log(config: RunnableConfig | None) -> EventLog:
    log = ((config or {}).get("configurable") or {}).get("event_log")
    return log if isinstance(log, EventLog) else EventLog(echo=True)


def _short(pid: str, state: ComparisonState) -> str:
    return {p: a for a, p in paper_aliases(state.selected_paper_ids).items()}.get(pid, pid[:12])


def run_cost(services: Services) -> int:
    """Worst-case model calls of one agent run (tool rounds plus the structured call)."""
    return services.settings.max_tool_rounds + 1


# ------------------------------------------------------------------------- nodes


def make_nodes(services: Services) -> dict[str, Callable[..., dict[str, Any]]]:
    """Create the graph's node functions, bound to the shared services."""
    settings = services.settings

    def prepare_request(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Start a new question: append it to the conversation and reset the per-question fields."""
        log = _log(config)
        is_follow_up = any(isinstance(m, HumanMessage) for m in state.conversation)
        run_id = uuid.uuid4().hex[:8]
        log.run_id = run_id
        conversation = [*state.conversation, HumanMessage(state.question)]
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id", state.thread_id)
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "question": state.question.strip(),
            "conversation": conversation,
            "is_follow_up": is_follow_up,
            # per-question reset
            "analyses": {},
            "evidence": {},
            "condition_checks": {},
            "repair_targets": [],
            "unavailable_paper_ids": [],
            "errors": [],
            "draft": None,
            "review": None,
            "last_reviewed": None,
            "next_action": None,
            "final_report": None,
            "revision_count": 0,
            "llm_calls": 0,
            "status": "running",
        }

    def analyze_papers(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Run the Paper Analyst on every selected paper, or only on the flagged papers during a repair."""
        log = _log(config)
        budget = CallBudget(state.llm_calls, settings.max_llm_calls)
        repair = bool(state.repair_targets)
        targets = state.repair_targets if repair else state.selected_paper_ids
        analyses = dict(state.analyses)
        evidence = dict(state.evidence)
        checks = dict(state.condition_checks)
        unavailable = list(state.unavailable_paper_ids)
        errors = list(state.errors)

        for pid in targets:
            paper = services.store.get_paper(pid)
            if paper is None or paper.status != "ready":
                errors.append(f"{_short(pid, state)}: paper is not ingested or not ready.")
                if pid not in unavailable and pid not in analyses:
                    unavailable.append(pid)
                continue
            issues = _issues_for_paper(state, pid) if repair else []
            log.info("analyzing paper", f"Paper Analyst ({_short(pid, state)})", paper=_short(pid, state), repair=repair)
            run, ctx = run_analyst(state, pid, services, budget, log, evidence, issues)
            evidence = ctx.evidence
            if run.output is not None:
                old = analyses.get(pid)
                analyses[pid] = run.output
                if old:  # a check never survives replacement of an experiment it references
                    old_ids = {x.experiment_id for x in old.experiments}
                    checks = {k: c for k, c in checks.items() if c.left_experiment_id not in old_ids and c.right_experiment_id not in old_ids}
                if pid in unavailable:
                    unavailable.remove(pid)
            else:
                errors.append(f"Analyst failed for {_short(pid, state)} ({'repair' if repair else 'first pass'}): {run.error}")
                if not repair and pid not in unavailable:
                    unavailable.append(pid)
        if state.fault_injection and not repair:
            _inject_fault(state, analyses, log)
        return {
            "analyses": analyses,
            "evidence": evidence,
            "condition_checks": checks,
            "unavailable_paper_ids": unavailable,
            "llm_calls": budget.used,
            "errors": errors,
        }

    def compare_papers(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Run the Comparison Analyst; a new draft clears the previous review."""
        log = _log(config)
        budget = CallBudget(state.llm_calls, settings.max_llm_calls)
        run, ctx = run_comparator(state, services, budget, log, dict(state.evidence), dict(state.condition_checks))
        update: dict[str, Any] = {
            "draft": run.output,  # None on failure: an old draft is never reviewed again
            "review": None,  # a new draft invalidates the current review
            "condition_checks": ctx.condition_checks,
            "evidence": ctx.evidence,
            "llm_calls": budget.used,
        }
        if run.output is None:
            update["errors"] = [*state.errors, f"Comparator failed: {run.error}"]
        return update

    def review_comparison(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Run the Evidence Reviewer on the current draft."""
        log = _log(config)
        budget = CallBudget(state.llm_calls, settings.max_llm_calls)
        run, ctx = run_reviewer(state, services, budget, log, dict(state.evidence))
        update: dict[str, Any] = {"review": run.output, "evidence": ctx.evidence, "llm_calls": budget.used}
        if run.output is None:
            update["errors"] = [*state.errors, f"Reviewer failed: {run.error}"]
        return update

    def route_review(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Decide the next step from the review: finalize, re-analyze flagged papers, or revise the comparison.

        Also saves the last reviewed snapshot, which the report uses if a later repair fails.
        """
        log = _log(config)
        update: dict[str, Any] = {}
        review, draft = state.review, state.draft

        if review is not None and draft is not None and review.accepted_claim_ids:
            update["last_reviewed"] = ReviewedSnapshot(
                draft=draft,
                review=review,
                analyses={pid: state.analyses[pid] for pid in draft.paper_ids if pid in state.analyses},
                evidence=state.evidence,
                condition_checks=state.condition_checks,
            )

        def finish(reason: str) -> dict[str, Any]:
            log.info("route_review -> finalize", reason=reason)
            return {**update, "next_action": "finalize", "repair_targets": []}

        # Rule 1
        if review is None or draft is None:
            return finish("review missing or invalid")
        problems = reference_problems(draft, state.analyses, state.evidence)
        # Rule 2
        if trusted_pass(review, draft, state.analyses) and not problems:
            return finish("trusted pass")

        wants_evidence = review.verdict == "needs_evidence" or bool(problems)
        # Individual-paper claims are written by the Analyst, so only re-analysis can fix
        # them, whatever the verdict. Cross-paper claims are fixed by the Comparator.
        targets = _repair_targets(state, problems, analysis_claims_only=not wants_evidence)
        route = "analyze" if targets else "compare"
        runs = (len(targets) + 2) if route == "analyze" else 2
        cost = runs * run_cost(services)
        # Rule 3
        if state.revision_count >= settings.max_revisions:
            return finish(f"revision limit {settings.max_revisions} reached")
        if state.llm_calls + cost > settings.max_llm_calls:
            return finish(f"repair needs up to {cost} calls; {settings.max_llm_calls - state.llm_calls} left")
        # Rules 4 and 5
        log.info(f"route_review -> {route}", verdict=review.verdict,
                 targets=[_short(t, state) for t in targets] if route == "analyze" else [])
        return {
            **update,
            "next_action": route,
            "repair_targets": targets if route == "analyze" else [],
            "revision_count": state.revision_count + 1,
        }

    def finalize(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        """Set the final status and write the report from the last reviewed snapshot."""
        snap = state.last_reviewed
        if snap is None:
            status = "failed"
        elif (
            trusted_pass(snap.review, snap.draft, snap.analyses)
            and not reference_problems(snap.draft, snap.analyses, snap.evidence)
            and not state.unavailable_paper_ids
        ):
            status = "completed"
        else:
            status = "partial"
        papers = {pid: p for pid in state.selected_paper_ids if (p := services.store.get_paper(pid))}
        report = render_report(
            snap,
            question=state.question,
            selected_paper_ids=state.selected_paper_ids,
            papers=papers,
            status=status,
            unavailable_paper_ids=state.unavailable_paper_ids,
            errors=state.errors,
        )
        answer = AIMessage(answer_summary(snap, status, state.question, state.selected_paper_ids))
        return {
            "status": status,
            "final_report": report,
            "conversation": [*state.conversation, answer],
            "repair_targets": [],
        }

    return {
        "prepare_request": prepare_request,
        "analyze_papers": analyze_papers,
        "compare_papers": compare_papers,
        "review_comparison": review_comparison,
        "route_review": route_review,
        "finalize": finalize,
    }


FAULT_CLAIM_TEXT = (
    "The authors report that the method was evaluated on a single private dataset of 12 images, "
    "reaching 100% accuracy, and state that the approach has no limitations."
)


def _inject_fault(state: ComparisonState, analyses: dict, log: EventLog) -> None:
    """Labelled fixture: add one unsupported claim to the first analyzed paper (first pass only).

    The claim cites a real passage of that paper that does not support it, so the
    Evidence Reviewer must detect it on its own. The label lives in the claim ID suffix
    (-f1), the event log, and the UI, not in the text the reviewer reads.
    """
    for pid in state.selected_paper_ids:
        analysis = analyses.get(pid)
        if analysis and analysis.claims:
            alias = _short(pid, state)
            claim = Claim(
                claim_id=f"{alias}-f1",
                dimension=analysis.claims[0].dimension,
                text=FAULT_CLAIM_TEXT,
                paper_ids=[pid],
                evidence_ids=analysis.claims[0].evidence_ids[:1],
                kind="reported",
            )
            analyses[pid] = analysis.model_copy(update={"claims": [*analysis.claims, claim]})
            log.info("FAULT INJECTION: unsupported claim added", "Fixture", claim_id=claim.claim_id, text=claim.text)
            return


def _issues_for_paper(state: ComparisonState, pid: str) -> list[ReviewIssue]:
    """Reviewer issues that concern one paper: on the paper, its claims, or cross-paper claims about it."""
    if state.review is None:
        return []
    owned = {c.claim_id for c in state.analyses[pid].claims} if pid in state.analyses else set()
    cross = {c.claim_id: c.paper_ids for c in (state.draft.cross_claims if state.draft else [])}
    return [
        i for i in state.review.issues
        if i.paper_id == pid or (i.claim_id in owned) or (i.claim_id in cross and pid in cross[i.claim_id])
    ]


def _repair_targets(
    state: ComparisonState, problems: dict[str, list[str]], analysis_claims_only: bool = False
) -> list[str]:
    """Papers to re-analyze: named by blocking issues (directly or via their claim) or by
    broken references. With `analysis_claims_only`, only issues about individual-paper
    claims (or about a paper with no claim) count; cross-paper claims go to the Comparator."""
    analysis_owner = {c.claim_id: c.paper_ids for a in state.analyses.values() for c in a.claims}
    cross_owner = {c.claim_id: c.paper_ids for c in (state.draft.cross_claims if state.draft else [])}
    owner = analysis_owner if analysis_claims_only else {**analysis_owner, **cross_owner}
    targets: list[str] = []
    issues = state.review.issues if state.review else []
    for issue in issues:
        if issue.severity != "blocking":
            continue
        if issue.paper_id and (not analysis_claims_only or not issue.claim_id or issue.claim_id in analysis_owner):
            targets.append(issue.paper_id)
        if issue.claim_id:
            targets += owner.get(issue.claim_id, [])
    for cid in problems:
        targets += owner.get(cid, [])
    return [t for t in dict.fromkeys(targets) if t in state.selected_paper_ids]


# ------------------------------------------------------------------------- gates


def gate_after_analysis(state: ComparisonState) -> str:
    """Continue to the comparison only if at least two papers have a valid analysis."""
    valid = [pid for pid in state.selected_paper_ids if pid in state.analyses]
    return "compare_papers" if len(valid) >= 2 else "finalize"


def gate_after_comparison(state: ComparisonState) -> str:
    """Continue to the review only if the comparison produced a valid draft."""
    return "review_comparison" if state.draft is not None else "finalize"


def route_after_review(state: ComparisonState) -> str:
    """Map the router's decision to the next node."""
    return {"analyze": "analyze_papers", "compare": "compare_papers"}.get(state.next_action or "", "finalize")


# ------------------------------------------------------------------------- build


def _logged(name: str, fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Wrap a node so the state fields it writes are logged."""
    def wrapper(state: ComparisonState, config: RunnableConfig) -> dict[str, Any]:
        update = fn(state, config)
        _log(config).node(name, {k: summarize_value(v) for k, v in update.items()})
        return update

    wrapper.__name__ = name
    return wrapper


def make_checkpointer() -> MemorySaver:
    """In-memory checkpointer that explicitly allows our Pydantic state types."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from pydantic import BaseModel

    from . import models

    allowed = [
        (models.__name__, name)
        for name, obj in vars(models).items()
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == models.__name__
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(services: Services, checkpointer: Any | None = None):
    """Compile once per process and keep it."""
    nodes = make_nodes(services)
    builder = StateGraph(ComparisonState)
    for name, fn in nodes.items():
        builder.add_node(name, _logged(name, fn))
    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "analyze_papers")
    builder.add_conditional_edges("analyze_papers", gate_after_analysis, ["compare_papers", "finalize"])
    builder.add_conditional_edges("compare_papers", gate_after_comparison, ["review_comparison", "finalize"])
    builder.add_edge("review_comparison", "route_review")
    builder.add_conditional_edges(
        "route_review", route_after_review, ["analyze_papers", "compare_papers", "finalize"]
    )
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else make_checkpointer())


def recursion_limit(services: Services) -> int:
    # Longest route: prepare, analyze, compare, review, route, then per repair
    # analyze, compare, review, route; then finalize.
    """Graph step limit that allows the longest route with every permitted repair."""
    return 6 + 4 * services.settings.max_revisions + 10


def run_config(thread_id: str, services: Services, log: EventLog | None = None) -> RunnableConfig:
    """Build the run configuration: thread ID, event log and recursion limit."""
    configurable: dict[str, Any] = {"thread_id": thread_id}
    if log is not None:
        configurable["event_log"] = log
    return {"configurable": configurable, "recursion_limit": recursion_limit(services)}


def new_question_input(
    question: str,
    selected_paper_ids: list[str] | None = None,
    dimensions: list[str] | None = None,
    fault_injection: bool = False,
) -> dict[str, Any]:
    """Graph input for a new user message. Selection/dimensions are kept if omitted."""
    data: dict[str, Any] = {"question": question, "fault_injection": fault_injection}
    if selected_paper_ids is not None:
        data["selected_paper_ids"] = selected_paper_ids
    if dimensions is not None:
        data["dimensions"] = dimensions
    return data
