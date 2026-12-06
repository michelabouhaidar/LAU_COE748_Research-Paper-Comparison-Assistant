"""Streamlit interface: a thin layer over ingestion and the compiled graph."""

from __future__ import annotations

import html
import json
import re
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from project.config import DEFAULT_DIMENSIONS  # noqa: E402
from project.graph import build_graph, new_question_input, run_config  # noqa: E402
from project.ingestion import IngestionError  # noqa: E402
from project.logging_utils import EventLog  # noqa: E402
from project.models import ComparisonState, paper_aliases  # noqa: E402
from project.reporting import released_claim_ids  # noqa: E402
from project.runtime import SetupError, build_services, validate_selection  # noqa: E402

# Used when the user leaves the question empty.
DEFAULT_QUESTION = "Compare these papers on the selected dimensions."

st.set_page_config(
    page_title="Paper Comparison",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
)

st.markdown(
    """
<style>
[data-testid="stMainMenu"], [data-testid="stStatusWidget"], [data-testid="stDecoration"],
#MainMenu, .stDeployButton, [data-testid="stAppDeployButton"] { display: none !important; }
/* keep the toolbar: it holds the button that reopens a collapsed sidebar */
[data-testid="stExpandSidebarButton"] { display: flex !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1150px; }
h1 { font-size: 1.7rem !important; font-weight: 650 !important; letter-spacing: -0.01em; }
h2, h3 { font-weight: 600 !important; }
section[data-testid="stSidebar"] h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; color: #5b6673; margin-bottom: 0.4rem; }
.paper-row { padding: 0.45rem 0; border-bottom: 1px solid #e3e7ec; }
.paper-row .t { font-size: 0.9rem; line-height: 1.3; }
.meta { color: #5b6673; font-size: 0.8rem; }
.chip { display: inline-block; padding: 0.15rem 0.6rem; margin: 0 0.4rem 0.4rem 0; border: 1px solid #d5dbe2;
        border-radius: 999px; background: #f4f6f8; font-size: 0.85rem; }
.chip b { color: #2b5a83; margin-right: 0.3rem; }
.badge { display: inline-block; padding: 0.05rem 0.55rem; border-radius: 4px; font-size: 0.75rem; font-weight: 600;
         text-transform: uppercase; letter-spacing: 0.04em; }
.badge.completed { background: #e3f2e8; color: #1a6b35; }
.badge.partial { background: #fbf1dc; color: #8a5a00; }
.badge.failed { background: #fbe4e4; color: #a3201d; }
.run-head { margin: 0.3rem 0 0.2rem 0; font-size: 1.15rem; font-weight: 600; }
.stats { color: #5b6673; font-size: 0.85rem; margin-bottom: 0.6rem; }
</style>
""",
    unsafe_allow_html=True,
)

STEP_LABELS = {
    "analyze_papers": "Paper Analyst",
    "compare_papers": "Comparison Analyst",
    "review_comparison": "Evidence Reviewer",
    "route_review": "Router",
    "finalize": "Report",
}
NEXT_ACTION = {"analyze": "re-analyze flagged papers", "compare": "revise the comparison", "finalize": "write the report"}


@st.cache_resource(show_spinner="Starting...")
def get_runtime():
    """Build clients, store, and the compiled graph with MemorySaver once per process.

    The state class is returned with the graph so both always come from the same
    module objects, even if Streamlit reloads `project.*` after a source edit.
    """
    services = build_services()
    return services, build_graph(services), ComparisonState


try:
    services, graph, StateModel = get_runtime()
except SetupError as exc:
    st.error(str(exc))
    st.stop()

store, settings = services.store, services.settings
ss = st.session_state
ss.setdefault("thread_id", uuid.uuid4().hex)
ss.setdefault("runs", [])
ss.setdefault("selection", None)  # papers locked for the current conversation


def new_conversation() -> None:
    """Start a new thread with an empty history."""
    ss.thread_id = uuid.uuid4().hex
    ss.runs = []
    ss.selection = None


papers = store.list_papers()
ready = [p for p in papers if p.status == "ready"]
by_id = {p.paper_id: p for p in papers}


def label(pid: str) -> str:
    """Display name of a paper: its title, or the file name."""
    p = by_id.get(pid)
    return (p.title or p.filename) if p else pid[:12]


def esc(text: str) -> str:
    """Escape text for HTML."""
    return html.escape(text or "")


# ------------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown("### Library")
    uploads = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")
    if uploads and st.button(f"Add {len(uploads)} file{'s' if len(uploads) > 1 else ''}", type="primary", use_container_width=True):
        for up in uploads:
            with st.spinner(f"Indexing {up.name}"):
                try:
                    paper, is_new = store.ingest(up.getvalue(), up.name)
                    if not is_new:
                        st.info(f"{up.name} is already in the library.")
                except IngestionError as exc:
                    st.error(f"{up.name}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"{up.name}: indexing failed ({type(exc).__name__}).")
        st.rerun()

    for p in papers:
        state = "" if p.status == "ready" else " · not indexed"
        st.markdown(
            f"<div class='paper-row'><div class='t'>{esc(p.title or p.filename)}</div>"
            f"<div class='meta'>{esc(p.filename)} · {p.page_count} pages{state}</div></div>",
            unsafe_allow_html=True,
        )
        if p.status != "ready" and st.button("Re-index", key=f"ri-{p.paper_id}"):
            with st.spinner("Re-indexing"):
                try:
                    store.ensure_indexed(p.paper_id)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Re-indexing failed ({type(exc).__name__}).")
            st.rerun()

    if papers:
        with st.expander("Remove a paper"):
            target = st.selectbox("Paper", [p.paper_id for p in papers], format_func=label, label_visibility="collapsed")
            if st.button("Remove", use_container_width=True):
                store.delete(target)
                st.rerun()

    st.markdown("### Session")
    if st.button("New conversation", use_container_width=True):
        new_conversation()
        st.rerun()
    st.markdown(
        f"<div class='meta'>Model: {esc(settings.llm_model)}<br>Embeddings: {esc(settings.embedding_model)}</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------- run


def checkpoint_rows(config, after_step: int) -> list[dict]:
    """Checkpoints MemorySaver wrote for this run, oldest first."""
    rows = []
    for snap in graph.get_state_history(config):
        step = snap.metadata.get("step", -1) if snap.metadata else -1
        if step <= after_step:
            continue
        v = snap.values or {}
        review, draft = v.get("review"), v.get("draft")
        rows.append({
            "step": step,
            "source": snap.metadata.get("source"),
            "next node": ", ".join(snap.next) or "(end)",
            "status": v.get("status"),
            "analyses": len(v.get("analyses") or {}),
            "draft": "yes" if draft else "no",
            "review": getattr(review, "verdict", None) if review else None,
            "next_action": v.get("next_action"),
            "revision_count": v.get("revision_count"),
            "llm_calls": v.get("llm_calls"),
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id", "")[-12:],
        })
    return sorted(rows, key=lambda r: r["step"])


def execute(question: str, selection: list[str] | None, dimensions: list[str] | None, shown_as: str,
            fault_injection: bool = False) -> None:
    """Run one question through the graph, show live progress and store the run."""
    log = EventLog(thread_id=ss.thread_id, echo=True)
    config = run_config(ss.thread_id, services, log)
    current = graph.get_state(config)
    after_step = current.metadata.get("step", -2) if current.metadata else -2
    started = time.time()
    with st.status("Running", expanded=True) as status:
        for update in graph.stream(new_question_input(question, selection, dimensions, fault_injection), config, stream_mode="updates"):
            for node, changes in update.items():
                changes = changes or {}
                if node not in STEP_LABELS:
                    continue
                line = f"**{STEP_LABELS[node]}**: "
                if node == "analyze_papers":
                    line += f"{len(changes.get('analyses', {}))} paper(s) analyzed"
                elif node == "compare_papers":
                    line += "draft written" if changes.get("draft") else "no valid draft"
                elif node == "review_comparison":
                    rv = changes.get("review")
                    line += f"{rv.verdict.replace('_', ' ')}, {len(rv.accepted_claim_ids)} claims accepted" if rv else "review failed"
                elif node == "route_review":
                    line += NEXT_ACTION.get(changes.get("next_action") or "", "-")
                elif node == "finalize":
                    line += changes.get("status", "")
                st.markdown(line)
        final = StateModel.model_validate(graph.get_state(config).values)
        seconds = time.time() - started
        status.update(label=f"Finished in {seconds:.0f} s", state="error" if final.status == "failed" else "complete", expanded=False)
    ss.runs.append({"question": shown_as, "state": final, "events": log.events, "seconds": seconds,
                    "checkpoints": checkpoint_rows(config, after_step)})


# ------------------------------------------------------------------------ main

st.title("Paper Comparison")

if ss.selection is None:
    if len(ready) < 2:
        st.info("Add at least two PDFs to the library (left panel).")
    with st.form("new-comparison"):
        selection = st.multiselect(
            "Papers",
            [p.paper_id for p in ready],
            format_func=label,
            max_selections=settings.max_papers,
            placeholder=f"Select 2 to {settings.max_papers} papers",
        )
        question = st.text_input(
            "Question (optional)",
            placeholder="For example: Are their accuracy results comparable?",
        )
        with st.expander("Dimensions"):
            dimensions = st.multiselect("Dimensions", DEFAULT_DIMENSIONS, default=DEFAULT_DIMENSIONS, label_visibility="collapsed")
        inject = st.checkbox(
            "Fault injection (demo)",
            help="Labelled fixture: adds one unsupported claim to the first paper so the reviewer rejects it "
                 "and the router takes a repair route.",
        )
        submitted = st.form_submit_button("Compare", type="primary", disabled=len(ready) < 2)
    if submitted:
        problems = validate_selection(selection, store, settings)
        if not dimensions:
            problems.append("Select at least one dimension.")
        for p in problems:
            st.error(p)
        if not problems:
            ss.selection = selection
            q = question.strip()
            shown_as = (q or "General comparison") + (" [fault injection]" if inject else "")
            execute(q or DEFAULT_QUESTION, selection, dimensions, shown_as=shown_as, fault_injection=inject)
            st.rerun()
else:
    chips = "".join(
        f"<span class='chip'><b>{a}</b>{esc(label(pid))}</span>" for a, pid in paper_aliases(ss.selection).items()
    )
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.markdown(chips, unsafe_allow_html=True)
    if right.button("New comparison", key="new-comparison", use_container_width=True):
        new_conversation()
        st.rerun()

# ---------------------------------------------------------------------- results


NODE_AGENT = {
    "prepare_request": "Graph (code)",
    "analyze_papers": "Paper Analyst",
    "compare_papers": "Comparison Analyst",
    "review_comparison": "Evidence Reviewer",
    "route_review": "Router (code)",
    "finalize": "Graph (code)",
}
GRAPH_EDGES = [
    ("START", "prepare_request"), ("prepare_request", "analyze_papers"),
    ("analyze_papers", "compare_papers"), ("analyze_papers", "finalize"),
    ("compare_papers", "review_comparison"), ("compare_papers", "finalize"),
    ("review_comparison", "route_review"),
    ("route_review", "analyze_papers"), ("route_review", "compare_papers"), ("route_review", "finalize"),
    ("finalize", "END"),
]


def tool_result(e) -> tuple[str, str]:
    """(outcome, short text) of a ToolMessage event, read from the tool envelope."""
    try:
        env = json.loads(e.payload.get("content") or "")
    except (TypeError, ValueError):
        return ("error" if e.payload.get("status") == "error" else "ok"), (e.payload.get("content") or "")[:160]
    if not env.get("ok"):
        return f"error: {env.get('error_code')}", (env.get("message") or "")[:160]
    data = env.get("data")
    if isinstance(data, dict):
        if "passages" in data:
            hits = [p for p in data["passages"] if isinstance(p, dict)]
            return "ok", f"{len(hits)} passages: " + ", ".join(f"{p.get('evidence_id')} (p.{p.get('pdf_page')})" for p in hits)
        if isinstance(data.get("page"), dict):
            page = data["page"]
            return "ok", f"{page.get('evidence_id')}: full page {page.get('pdf_page')}"
        if isinstance(data.get("check"), dict):
            chk = data["check"]
            return "ok", f"{chk.get('check_id')}: {chk.get('status')}"
    return "ok", json.dumps(data, default=str)[:160]


def message_label(e) -> str:
    """Expander title: agent | message type | tool name(s)."""
    agent = e.agent or "Graph"
    if e.kind == "message":
        if e.payload.get("tool_calls"):
            tools = ", ".join(c["name"] for c in e.payload["tool_calls"])
            return f"{agent} | {e.title} | calls: {tools}"
        if e.title == "ToolMessage":
            outcome, _ = tool_result(e)
            return f"{agent} | ToolMessage | tool: {e.payload.get('tool_name')} | {outcome}"
        return f"{agent} | {e.title}"
    if e.kind == "node":
        node = e.title.removeprefix("node ")
        return f"{NODE_AGENT.get(node, 'Graph')} | state update | node: {node}"
    if e.kind == "structured":
        errs = e.payload.get("validation_errors")
        return f"{agent} | {e.title}" + (f" | {len(errs)} validation error(s)" if errs else " | valid")
    return f"{agent} | {e.kind}: {e.title}"


def render_messages(events, key: str) -> None:
    """Show the message log with counts and filters by event type, agent and tool."""
    msgs = [e for e in events if e.kind == "message"]
    counts: dict[str, int] = {}
    for e in msgs:
        counts[e.title] = counts.get(e.title, 0) + 1
    n_tools = sum(len(e.payload.get("tool_calls", [])) for e in msgs)
    st.markdown(
        "".join(f"<span class='chip'><b>{v}</b>{esc(k)}</span>" for k, v in counts.items())
        + f"<span class='chip'><b>{n_tools}</b>tool calls</span>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    kinds = c1.multiselect("Event type", ["message", "node", "structured", "info", "error"],
                           default=["message", "structured", "info", "error"], key=f"kinds-{key}")
    agents = sorted({e.agent for e in events if e.agent})
    chosen = c2.multiselect("Agent", agents, default=agents, key=f"agents-{key}")
    tool_names = sorted({e.payload.get("tool_name") for e in msgs if e.payload.get("tool_name")})
    tool_filter = c3.multiselect("Tool", tool_names, default=[], placeholder="All", key=f"tools-{key}")
    for e in events:
        if e.kind not in kinds or (e.agent and e.agent not in chosen):
            continue
        if tool_filter:
            used = {c["name"] for c in e.payload.get("tool_calls", [])} | {e.payload.get("tool_name")}
            if not used & set(tool_filter):
                continue
        with st.expander(message_label(e)):
            payload = dict(e.payload)
            content = payload.pop("content", None)
            if content:
                st.text(content[:6000])
            if payload:
                st.json(payload, expanded=e.kind != "message")


def steps_of(events) -> list[dict]:
    """Group events by graph step: a node's events come before its node event."""
    steps, pending = [], []
    for e in events:
        if e.kind != "node":
            pending.append(e)
            continue
        node = e.title.removeprefix("node ")
        msgs = [p for p in pending if p.kind == "message"]
        steps.append({
            "node": node,
            "update": e.payload,
            "events": pending,
            "model_calls": sum(1 for p in msgs if p.title.startswith("AIMessage")),
            "tool_calls": sum(len(p.payload.get("tool_calls", [])) for p in msgs),
        })
        pending = []
    return steps


def workflow_dot(path: list[str]) -> str:
    """Graphviz source of the workflow with the path of this run highlighted."""
    walked: dict[tuple[str, str], list[int]] = {}
    full = ["START", *path, "END"] if path and path[-1] == "finalize" else ["START", *path]
    for i, (a, b) in enumerate(zip(full, full[1:]), start=1):
        walked.setdefault((a, b), []).append(i)
    lines = ['digraph G { rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
             'fillcolor="#f4f6f8", color="#c4ccd5", fontcolor="#5b6673"];',
             'edge [color="#c4ccd5", fontname="Helvetica", fontsize=10, fontcolor="#2b5a83"];',
             'START [shape=circle, label="", width=0.2]; END [shape=doublecircle, label="", width=0.15];']
    for node in NODE_AGENT:
        label = f"{node}\\n{NODE_AGENT[node]}"
        if node in path:
            n = path.count(node)
            label += f"\\n(x{n})" if n > 1 else ""
            lines.append(f'{node} [label="{label}", fillcolor="#dce8f3", color="#2b5a83", fontcolor="#1d2733", penwidth=1.6];')
        else:
            lines.append(f'{node} [label="{label}"];')
    for a, b in GRAPH_EDGES:
        if (a, b) in walked:
            lines.append(f'{a} -> {b} [color="#2b5a83", penwidth=2.2, label="{",".join(map(str, walked[(a, b)]))}"];')
        else:
            lines.append(f'{a} -> {b} [style=dashed];')
    lines.append("}")
    return "\n".join(lines)


def render_workflow(run: dict) -> None:
    """Show the Workflow tab: path, routing decisions, steps and tool calls."""
    events = run["events"]
    steps = steps_of(events)
    path = [s["node"] for s in steps]
    st.markdown("##### Execution path")
    st.caption(" > ".join(path) or "-")
    st.graphviz_chart(workflow_dot(path), use_container_width=True)

    routes = [e for e in events if e.kind == "info" and e.title.startswith("route_review")]
    if routes:
        st.markdown("##### Routing decisions")
        st.dataframe(
            [{"decision": e.title.replace("route_review -> ", "go to: "),
              **{k: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v for k, v in e.payload.items()}}
             for e in routes],
            use_container_width=True, hide_index=True,
        )

    st.markdown("##### Steps")
    st.dataframe(
        [{"#": i, "node": s["node"], "agent": NODE_AGENT.get(s["node"], ""),
          "model calls": s["model_calls"], "tool calls": s["tool_calls"],
          "state fields written": ", ".join(s["update"])}
         for i, s in enumerate(steps, start=1)],
        use_container_width=True, hide_index=True,
    )

    results = {e.payload.get("tool_call_id"): e for e in events if e.kind == "message" and e.title == "ToolMessage"}
    rows = []
    for e in events:
        for c in e.payload.get("tool_calls", []) if e.kind == "message" else []:
            res = results.get(c["tool_call_id"])
            outcome, summary = tool_result(res) if res else ("no result", "")
            rows.append({"agent": e.agent, "tool": c["name"], "args": json.dumps(c["args"], default=str),
                         "tool_call_id": c["tool_call_id"], "outcome": outcome, "result": summary})
    st.markdown(f"##### Tool calls ({len(rows)})")
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_sources(state) -> None:
    """Show each claim with its source passages and pages."""
    snap = state.last_reviewed
    if snap is None:
        st.write("No reviewed claims.")
        return
    released = released_claim_ids(snap)
    alias_of = {pid: a for a, pid in paper_aliases(state.selected_paper_ids).items()}
    claims = [c for a in snap.analyses.values() for c in a.claims] + list(snap.draft.cross_claims)
    show_withheld = st.toggle("Show withheld claims", key=f"wh-{state.run_id}")
    for c in claims:
        ok = c.claim_id in released
        if not ok and not show_withheld:
            continue
        with st.expander(f"{'' if ok else '(withheld) '}{c.text[:120]} | {c.claim_id}"):
            st.markdown(f"<div class='meta'>{esc(c.dimension)} · {c.kind} · "
                        f"{', '.join(alias_of.get(p, p[:8]) for p in c.paper_ids)}</div>", unsafe_allow_html=True)
            st.write(c.text)
            for eid in c.evidence_ids:
                ev = snap.evidence.get(eid)
                if ev:
                    st.markdown(f"**{eid}**, {alias_of.get(ev.paper_id)}, page {ev.pdf_page}")
                    st.caption(ev.text)


def render_state(run: dict) -> None:
    """Show the State tab: checkpoints, updates per node, structured outputs and final state."""
    state = run["state"]
    st.markdown("##### Checkpoints (MemorySaver, this run)")
    st.caption(f"thread_id {state.thread_id}: one checkpoint per super-step; follow-ups continue this thread.")
    if run.get("checkpoints"):
        st.dataframe(run["checkpoints"], use_container_width=True, hide_index=True)

    st.markdown("##### State updates per node")
    for i, s in enumerate(steps_of(run["events"]), start=1):
        with st.expander(f"{i}. {s['node']} | {NODE_AGENT.get(s['node'], '')} | wrote: {', '.join(s['update'])}"):
            st.json(json.loads(json.dumps(s["update"], default=str)))

    st.markdown("##### Structured outputs")
    for e in run["events"]:
        if e.kind == "structured":
            with st.expander(message_label(e)):
                if e.payload.get("validation_errors"):
                    st.warning("Rejected by code validation, retried: " + "; ".join(e.payload["validation_errors"])[:800])
                st.json(json.loads(json.dumps(e.payload.get("output"), default=str)), expanded=3)

    st.markdown("##### Final state")
    render_state_summary(state)


def render_state_summary(state) -> None:
    """Show a compact view of the final state."""
    summary = {
        "thread_id": state.thread_id, "run_id": state.run_id, "is_follow_up": state.is_follow_up,
        "status": state.status, "llm_calls": state.llm_calls, "revision_count": state.revision_count,
        "papers": paper_aliases(state.selected_paper_ids), "dimensions": state.dimensions,
        "analyses": {k[:12]: {"claims": len(v.claims), "experiments": len(v.experiments)} for k, v in state.analyses.items()},
        "evidence_items": len(state.evidence),
        "condition_checks": {k: v.status for k, v in state.condition_checks.items()},
        "review": state.review.model_dump() if state.review else None,
        "unavailable_paper_ids": [p[:12] for p in state.unavailable_paper_ids], "errors": state.errors,
        "conversation": [f"{type(m).__name__}: {str(m.content)[:200]}" for m in state.conversation],
    }
    st.json(json.loads(json.dumps(summary, default=str)))


_CID = r"(?:P\d+(?:r\d+)?-[cfx]\d+|X(?:r\d+)?-c\d+)"


def strip_claim_ids(line: str) -> str:
    """Remove claim IDs (P1-c3, X-c1, ...) from a report line; evidence citations stay."""
    line = re.sub(rf"^(\s*- )\*\*{_CID}\*\* ?(\*\(interpretation\)\*)?: ",
                  lambda m: m.group(1) + (m.group(2) + " " if m.group(2) else ""), line)
    line = re.sub(rf"\s\({_CID}\)", "", line)
    return re.sub(rf"(Review issue \([a-z]+), {_CID}", r"\1", line)


def for_display(report: str, show_ids: bool = False) -> str:
    """Report as shown in the app: drop the H1 and question (shown above) and shrink headings."""
    out = []
    for line in report.splitlines():
        if not show_ids:
            line = strip_claim_ids(line)
        if line.startswith("# ") or line.startswith("**Question:**"):
            continue
        if line.startswith("### "):
            line = "##### " + line[4:]
        elif line.startswith("## "):
            line = "#### " + line[3:]
        out.append(line)
    return "\n".join(out)


def render_run(run: dict, index: int) -> None:
    """Show one run with its five tabs."""
    state = run["state"]
    st.markdown(
        f"<div class='run-head'>{esc(run['question'])}</div>"
        f"<div class='stats'><span class='badge {state.status}'>{state.status}</span>&nbsp; "
        + f"{state.llm_calls} model calls · {state.revision_count} repair(s) · {run['seconds']:.0f} s</div>",
        unsafe_allow_html=True,
    )
    report, sources, workflow, messages, raw = st.tabs(["Report", "Sources", "Workflow", "Messages", "State"])
    with report:
        c1, c2 = st.columns([1, 1], vertical_alignment="center")
        show_ids = c1.toggle("Show claim IDs", key=f"ids-{index}")
        with c2:
            st.download_button("Download Markdown", state.final_report or "", file_name=f"comparison-{state.run_id}.md",
                               mime="text/markdown", key=f"dl-{index}")
        st.markdown(for_display(state.final_report or "", show_ids))
    with sources:
        render_sources(state)
    with workflow:
        render_workflow(run)
    with messages:
        render_messages(run["events"], str(index))
    with raw:
        render_state(run)


if ss.runs:
    shown = len(ss.runs) - 1
    if len(ss.runs) > 1:
        shown = st.selectbox(
            "Question",
            list(range(len(ss.runs) - 1, -1, -1)),
            format_func=lambda i: f"{i + 1}. {ss.runs[i]['question']}",
        )
    render_run(ss.runs[shown], shown)

if ss.selection is not None:
    follow = st.chat_input("Ask a follow-up about these papers")
    if follow and follow.strip():
        execute(follow.strip(), None, None, shown_as=follow.strip())
        st.rerun()
