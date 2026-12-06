"""Deterministic checks, release filtering, and Markdown report rendering."""

from __future__ import annotations

import re
from collections import defaultdict

from .models import (
    Claim,
    Comparison,
    Evidence,
    Paper,
    PaperAnalysis,
    ReviewedSnapshot,
    ReviewResult,
    paper_aliases,
)


def all_draft_claims(draft: Comparison, analyses: dict[str, PaperAnalysis]) -> list[Claim]:
    """Return every claim in a draft: the papers' claims and the cross-paper claims."""
    claims = [c for pid in draft.paper_ids if pid in analyses for c in analyses[pid].claims]
    return claims + list(draft.cross_claims)


def reference_problems(
    draft: Comparison, analyses: dict[str, PaperAnalysis], evidence: dict[str, Evidence]
) -> dict[str, list[str]]:
    """Deterministic reference checks. Returns claim_id -> problems."""
    problems: dict[str, list[str]] = defaultdict(list)
    for claim in all_draft_claims(draft, analyses):
        if not claim.evidence_ids:
            problems[claim.claim_id].append("no evidence")
        cited_papers = set()
        for eid in claim.evidence_ids:
            ev = evidence.get(eid)
            if ev is None:
                problems[claim.claim_id].append(f"missing evidence {eid}")
            elif ev.paper_id not in claim.paper_ids:
                problems[claim.claim_id].append(f"evidence {eid} from another paper")
            else:
                cited_papers.add(ev.paper_id)
        for pid in claim.paper_ids:
            if pid not in draft.paper_ids:
                problems[claim.claim_id].append("paper not in request")
            elif pid not in cited_papers and claim.evidence_ids:
                problems[claim.claim_id].append("a listed paper has no cited evidence")
    claim_ids = {c.claim_id for c in all_draft_claims(draft, analyses)}
    for dim, row in draft.matrix.items():
        for pid, ids in row.items():
            for cid in ids:
                if cid not in claim_ids:
                    problems[cid].append(f"matrix cell {dim} references an unknown claim")
    return dict(problems)


def trusted_pass(review: ReviewResult | None, draft: Comparison | None, analyses: dict[str, PaperAnalysis]) -> bool:
    """A `pass` counts only with no blocking issue and every draft claim accepted."""
    if review is None or draft is None or review.verdict != "pass":
        return False
    if any(i.severity == "blocking" for i in review.issues):
        return False
    ids = {c.claim_id for c in all_draft_claims(draft, analyses)}
    return set(review.accepted_claim_ids) == ids


def released_claim_ids(snapshot: ReviewedSnapshot) -> set[str]:
    """Claims shown in the report: accepted by the reviewer and with valid references."""
    accepted = set(snapshot.review.accepted_claim_ids)
    broken = reference_problems(snapshot.draft, snapshot.analyses, snapshot.evidence)
    return {cid for cid in accepted if cid not in broken}


# ------------------------------------------------------------------- rendering


def _cite(claim: Claim, evidence: dict[str, Evidence], alias_of: dict[str, str]) -> str:
    refs = []
    for eid in claim.evidence_ids:
        ev = evidence.get(eid)
        if ev:
            refs.append(f"{eid}, {alias_of.get(ev.paper_id, '?')} p.{ev.pdf_page}")
    return f" [{'; '.join(refs)}]" if refs else ""


def _claim_line(claim: Claim, evidence: dict[str, Evidence], alias_of: dict[str, str]) -> str:
    label = " *(interpretation)*" if claim.kind == "interpretation" else ""
    return f"- **{claim.claim_id}**{label}: {claim.text}{_cite(claim, evidence, alias_of)}"


def _short(text: str, n: int = 140) -> str:
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


def _no_block_syntax(text: str) -> str:
    """Stop a passage like '4. Results ...' from rendering as a numbered list."""
    text = re.sub(r"^(\d+)\.", r"\1\\.", text.lstrip())
    return "\\" + text if text[:1] in "#-*+>" else text


def _md(text: str | None) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def render_report(
    snapshot: ReviewedSnapshot | None,
    *,
    question: str,
    selected_paper_ids: list[str],
    papers: dict[str, Paper],
    status: str,
    unavailable_paper_ids: list[str],
    errors: list[str],
) -> str:
    """Write the Markdown report from the last reviewed snapshot and the run status."""
    aliases = paper_aliases(selected_paper_ids)
    alias_of = {pid: a for a, pid in aliases.items()}
    out: list[str] = ["# Research paper comparison", "", f"**Question:** {question}", ""]
    meaning = {
        "completed": "All implemented checks passed. This does not guarantee scientific correctness.",
        "partial": "Only reviewer-accepted claims are shown; some content is missing or unresolved.",
        "failed": "No reviewed result could be produced.",
    }
    out += [f"**Status:** `{status}`: {meaning.get(status, '')}", ""]

    out += ["## Selected papers", "", "| Paper | Title | File | Pages | Analysis |", "| --- | --- | --- | --- | --- |"]
    for alias, pid in aliases.items():
        p = papers.get(pid)
        avail = "unavailable" if pid in unavailable_paper_ids else "available"
        out.append(f"| {alias} | {_md(p.title if p else None)} | {_md(p.filename if p else pid[:12])} | {p.page_count if p else '?'} | {avail} |")
    out.append("")

    if snapshot is None:
        out += ["## Why no result was produced", ""]
        out += [f"- {e}" for e in errors] or ["- No reviewed draft was available."]
        out += ["", "Try again, select different papers, or check the provider settings and the developer log."]
        return "\n".join(out)

    released = released_claim_ids(snapshot)
    ev = snapshot.evidence
    draft = snapshot.draft
    cited: set[str] = set()

    # 1. Individual analyses
    out += ["## Individual paper analyses", ""]
    for alias, pid in aliases.items():
        p = papers.get(pid)
        out.append(f"### {alias}: {p.title if p and p.title else pid[:12]}")
        analysis = snapshot.analyses.get(pid)
        if analysis is None:
            out += ["", "_No reviewed analysis is available for this paper._", ""]
            continue
        by_dim: dict[str, list[Claim]] = defaultdict(list)
        for c in analysis.claims:
            if c.claim_id in released:
                by_dim[c.dimension].append(c)
                cited.update(c.evidence_ids)
        if not by_dim:
            out += ["", "_No claims for this paper passed review._"]
        for dim, claims in by_dim.items():
            out += ["", f"**{dim.capitalize()}**", ""] + [_claim_line(c, ev, alias_of) for c in claims]
        exps = [x for x in analysis.experiments if all(e in ev for e in x.evidence_ids)]
        if exps:
            out += ["", "**Experimental contexts** (structured extraction, linked to source evidence)", "",
                    "| ID | Model | Dataset / split | Metric (unit) | Baseline | Result | Evidence |",
                    "| --- | --- | --- | --- | --- | --- | --- |"]
            for x in exps:
                cited.update(x.evidence_ids)
                ds = " / ".join(v for v in (x.dataset, x.split) if v)
                metric = f"{x.metric or ''}{f' ({x.unit})' if x.unit else ''}"
                refs = ", ".join(f"{e} p.{ev[e].pdf_page}" for e in x.evidence_ids)
                out.append(f"| {x.experiment_id} | {_md(x.model)} | {_md(ds)} | {_md(metric)} | {_md(x.baseline)} | {_md(x.result_text)} | {refs} |")
        out.append("")

    # 2. Matrix
    out += ["## Comparison matrix", ""]
    cols = [pid for pid in aliases.values()]
    claim_text = {c.claim_id: c.text for a in snapshot.analyses.values() for c in a.claims}
    out.append("| Dimension | " + " | ".join(alias_of[p] for p in cols) + " |")
    out.append("| --- |" + " --- |" * len(cols))
    for dim, row in draft.matrix.items():
        cells = []
        for pid in cols:
            ids = [cid for cid in row.get(pid, []) if cid in released]
            parts = [f"{_md(_short(claim_text.get(cid, '')))} ({cid})" for cid in ids]
            cells.append(" • ".join(parts) if parts else "-")
        out.append(f"| {_md(dim)} | " + " | ".join(cells) + " |")
    out.append("")

    # 3. Cross-paper explanation
    out += ["## Cross-paper explanation", ""]
    cross = [c for c in draft.cross_claims if c.claim_id in released]
    for c in cross:
        cited.update(c.evidence_ids)
    out += [_claim_line(c, ev, alias_of) for c in cross] or ["_No cross-paper claim passed review._"]
    checks = [snapshot.condition_checks[c] for c in draft.condition_check_ids if c in snapshot.condition_checks]
    if checks:
        out += ["", "**Experimental-condition checks** (deterministic; a match does not prove equivalence)", "",
                "| Pair | Status | Fields that differ or are unknown |", "| --- | --- | --- |"]
        for chk in checks:
            diffs = [f"{k}: {_md(v.left) or '?'} vs {_md(v.right) or '?'} ({v.result})" for k, v in chk.fields.items() if v.result != "match"]
            out.append(f"| {chk.left_experiment_id} vs {chk.right_experiment_id} | {chk.status} | {'; '.join(diffs) or '-'} |")
    out.append("")

    # 4/5. Gaps
    out += ["## Missing evidence, limitations, and open issues", ""]
    gaps: list[str] = []
    for pid in unavailable_paper_ids:
        gaps.append(f"- {alias_of.get(pid, pid[:12])} is unavailable: no valid analysis could be produced.")
    for pid, analysis in snapshot.analyses.items():
        if analysis.missing_dimensions:
            gaps.append(f"- {alias_of.get(pid)}: no supporting evidence found for {', '.join(analysis.missing_dimensions)} (absence of evidence, not a negative finding).")
        for w in analysis.extraction_warnings[:5]:
            gaps.append(f"- {alias_of.get(pid)} extraction: {w}")
    gaps += [f"- Unresolved: {u}" for u in draft.unresolved]
    total = len(all_draft_claims(draft, snapshot.analyses))
    withheld = total - len(released & {c.claim_id for c in all_draft_claims(draft, snapshot.analyses)})
    if withheld:
        gaps.append(f"- {withheld} of {total} draft claims were withheld because they did not pass review.")
    for issue in snapshot.review.issues:
        if issue.claim_id is None or issue.claim_id not in released:
            where = ", ".join(x for x in (issue.claim_id, alias_of.get(issue.paper_id or "", "")) if x)
            gaps.append(f"- Review issue ({issue.severity}{', ' + where if where else ''}): {issue.explanation}")
    out += gaps or ["- None recorded."]
    out.append("")

    # Evidence appendix
    out += ["## Evidence appendix", ""]
    for eid in sorted(cited, key=lambda e: (int(e[1:]) if e[1:].isdigit() else 10**9, e)):
        e = ev.get(eid)
        if not e:
            continue
        p = papers.get(e.paper_id)
        out += [f"**{eid}**: {alias_of.get(e.paper_id)} ({_md(p.title if p else '')}), PDF page {e.pdf_page}, {e.source_kind}"]
        out += ["", "> " + _no_block_syntax(e.text.replace("\n", " ")), ""]
    return "\n".join(out)


def answer_summary(snapshot: ReviewedSnapshot | None, status: str, question: str, selected_paper_ids: list[str]) -> str:
    """Short released answer stored in the conversation for follow-up context."""
    if snapshot is None:
        return f"[{status}] No reviewed answer could be produced for: {question}"
    released = released_claim_ids(snapshot)
    cross = [c.text for c in snapshot.draft.cross_claims if c.claim_id in released]
    if not cross:
        cross = [c.text for a in snapshot.analyses.values() for c in a.claims if c.claim_id in released][:4]
    return f"[{status}] " + " ".join(cross[:6])
