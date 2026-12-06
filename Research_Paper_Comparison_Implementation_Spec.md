# Research Paper Comparison Assistant - Implementation Specification

| Item | Value |
| --- | --- |
| Course | COE548 Final Project: *Building a Specialized Multi-Agent LLM System Using LangChain and LangGraph* |
| Team | 4 students |
| Due | December 5, 2026 |
| Deliverables | Public GitHub repository URL, repository ZIP, PDF report (≤ 6 pages), demo video (≤ 4 minutes) |

`MUST` marks a course requirement or a rule the design depends on.

## Contents

- [Purpose and scope](#purpose-and-scope)
- [Course requirements traceability](#course-requirements-traceability)
- [Architecture](#architecture)
- [Runtime, configuration, and budgets](#runtime-configuration-and-budgets)
- [Ingestion and retrieval](#ingestion-and-retrieval)
- [Data model and state](#data-model-and-state)
- [Tools](#tools)
- [Agents](#agents)
- [Graph and routing](#graph-and-routing)
- [Checkpointing and follow-ups](#checkpointing-and-follow-ups)
- [Report](#report)
- [Logging, errors, and safeguards](#logging-errors-and-safeguards)
- [User interface](#user-interface)
- [Testing and evaluation](#testing-and-evaluation)
- [Submission](#submission)
- [References](#references)

---

## Purpose and scope

The app compares 2 to 5 uploaded research papers in response to a research question. It MUST explain each paper, compare their methods and experiments, and link every factual claim to source text the user can inspect.

**Why three agents:**

| Agent | Why it is separate |
| --- | --- |
| Paper Analyst | Works on one paper at a time with deep retrieval; must not mix papers. |
| Comparison Analyst | Needs all analyses at once, plus the experiment-condition tool the Analyst does not have. |
| Evidence Reviewer | Judges claims independently of the agent that wrote them, and can send work back. |

**In scope:** English, text-based PDFs from one research area. Dimensions: research problem, methodology, experimental setup, findings, author-reported limitations, and experimental comparability. Same-thread follow-up questions. A Markdown report with evidence, shown in a simple Streamlit UI.

**Out of scope:** paper discovery, web research, OCR, fine-tuning, and reliable extraction of figures, equations, or complex tables. When extraction loses information, the report says so and omits the unsupported conclusion.

## Course requirements traceability

| Requirement | How this project meets it |
| --- | --- |
| ≥ 3 agents coordinated through shared state in a multi-node LangGraph workflow | Analyst, Comparator, Reviewer with separate prompts and outputs |
| ≥ 1 meaningful conditional edge | Review verdict routes to re-analysis, re-comparison, or finalize |
| ≥ 3 tools: vector RAG + 2 more, ≥ 1 custom | T1 (RAG), T2 and T3 (custom) |
| ≥ 2 agents with different toolsets | Analyst {T1, T2} vs Comparator {T1, T3}, enforced by the dispatcher |
| Pydantic `BaseModel` state with mixed types, `Optional` fields, partial updates | `ComparisonState` |
| In-memory checkpointing with `MemorySaver` | Same-thread follow-up keeps papers and conversation |
| ≥ 1 agent with Pydantic structured output | All three agents return validated Pydantic objects |
| Print actual message types and tool calls | `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` logged with tool-call data |
| Prompting, conversation management, error handling, safeguards | Role prompts, bounded history, structured errors, injection and scope checks |
| Reproducible team submission | Public repo, ZIP, report, demo; no committed keys; paid APIs and reused code identified |

The UI is not graded on looks; Streamlit is our choice, not a requirement.

---

## Architecture

```mermaid
flowchart LR
    S([START]) --> P[prepare_request]
    P --> A[analyze_papers<br/>Paper Analyst]
    A -- "≥ 2 valid analyses" --> C[compare_papers<br/>Comparison Analyst]
    A -- "fewer than 2" --> F
    C -- "valid draft" --> R[review_comparison<br/>Evidence Reviewer]
    C -- "no draft" --> F
    R --> RR[route_review]
    RR -- pass --> F[finalize]
    RR -- needs_evidence --> A
    RR -- needs_revision --> C
    RR -- "limit reached / review failed" --> F
    F --> E([END])
```

Only the three agent nodes call the LLM. `prepare_request`, `route_review`, `finalize`, and the two gates are plain Python.

**Modules, in implementation order:**

| # | Module | Responsibility |
| --- | --- | --- |
| 1 | `config.py`, `models.py` | Validated settings; Pydantic records and state. |
| 2 | `ingestion.py` | PDF validation, page text, chunking, Chroma indexing. |
| 3 | `tools.py` | T1–T3 and the dispatcher that enforces permissions and scope. |
| 4 | `agents.py`, `prompts/` | Shared tool-calling loop, three role prompts, LLM call counter. |
| 5 | `graph.py` | `StateGraph(ComparisonState)`, routing, `MemorySaver`. |
| 6 | `reporting.py`, `logging_utils.py` | Release filtering, Markdown report, message logging. |
| 7 | `app.py` | Thin Streamlit layer; no agent logic. |
| 8 | `README.md` | Setup and run instructions. |

## Runtime, configuration, and budgets

### Stack

Python 3.12; LangChain (model, tool, and message interfaces) and LangGraph (workflow); Pydantic; PyMuPDF; Chroma; one embedding model; one chat model that supports tool calling and structured output (e.g. Gemini or OpenAI), shared by all agents; Streamlit. No GPU or training needed.

Before pinning versions in `uv.lock`, run a smoke test that confirms tool calling and structured output work with the chosen model and library versions.

### Settings

Environment: `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_MODEL`, the provider API key, `DATA_DIR`. Commit `.env.example`, never real keys.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MAX_PAPERS` | 5 | Max papers per comparison (min is always 2). |
| `MAX_FILE_MB` | 20 | Max upload size. |
| `MAX_PAGES` | 60 | Max pages per paper. |
| `CHUNK_CHARS` | 1800 | Chunk length. |
| `CHUNK_OVERLAP` | 250 | Overlap between chunks on the same page; must be < `CHUNK_CHARS`. |
| `RETRIEVAL_K` | 4 | Passages per search, per paper (1–8). |
| `MAX_TOOL_ROUNDS` | 3 | Tool-call rounds per agent run. |
| `MAX_REVISIONS` | 2 | Repair cycles after the first review (so at most 3 reviews). |
| `MAX_LLM_CALLS` | 40 | Total model calls per question, including retries. |

A **tool round** is one model response plus running all the tool calls it requested.

### Budgets

- One counter, `llm_calls`, increments **before** every model request, including retries and structured-output calls. Disable SDK auto-retries or count them.
- One agent run costs at most `MAX_TOOL_ROUNDS + 1 = 4` calls (plus 1 if structured output is retried). A full pass on 5 papers is 7 agent runs ≈ 28 calls, so the defaults cannot pay for two full re-analyses. Repairs therefore re-run only the affected papers.
- `route_review` starts a repair only if `revision_count < MAX_REVISIONS` **and** `llm_calls + 4 × (agent runs in that repair route) ≤ MAX_LLM_CALLS`. Otherwise it finalizes.
- If the limit is hit inside a node, that node stops and fails.
- Send each model call only the claims and evidence excerpts it needs, never full papers.

## Ingestion and retrieval

Ingestion is built and tested before the agents.

1. **Validate** size, page count, and extractable text. Reject encrypted, unreadable, or scanned PDFs with a clear message.
2. **Identify** each paper by `paper_id = SHA-256(pdf bytes)`; re-uploads are deduplicated. Storage paths are generated, never taken from the filename.
3. **Extract** text page by page with PyMuPDF, numbering pages from 1. Check the demo PDFs for column-order and table problems.
4. **Chunk** each page separately (chunks never cross pages). Each chunk stores `paper_id`, `pdf_page`, and a deterministic `chunk_id` (from paper, page, and offset), so re-indexing is idempotent.
5. **Index** into one Chroma collection, recording the embedding model used. Mark the paper ready only after indexing succeeds; clean up a failed attempt before retrying.

Retrieval rules:

- Search **each selected paper separately**, filtering by `paper_id` in code (Chroma metadata filter). A global top-k search MUST NOT replace per-paper search.
- Create the embedding and Chroma clients once and reuse them.
- Similarity scores show relevance, not correctness.
- Graph state never holds clients, models, file handles, or PDF bytes.

## Data model and state

### Records

All records are Pydantic models (`Field(default_factory=...)` for mutable defaults). **Code assigns every ID.** The model only cites evidence IDs that tools returned to it and claim IDs it was shown.

| Record | Fields | Notes |
| --- | --- | --- |
| `Paper` | `paper_id`, `filename`, `title: str \| None`, `page_count`, `status` | |
| `Evidence` | `evidence_id`, `paper_id`, `pdf_page`, `chunk_id: str \| None`, `text` | Created only by T1/T2. |
| `Claim` | `claim_id`, `dimension`, `text`, `paper_ids: list[str]`, `evidence_ids: list[str]`, `kind: Literal['reported','interpretation']` | Interpretations are labeled in the report. |
| `Experiment` | `experiment_id`, `paper_id`, `model`, `dataset`, `split`, `metric`, `unit`, `baseline`, `evaluation_setting`, `hardware`, `result_text` (all `str \| None`), `evidence_ids` | One record per experimental context. |
| `PaperAnalysis` | `paper_id`, `claims`, `experiments`, `missing_dimensions`, `extraction_warnings` | A missing dimension means no support was found, not a negative finding. |
| `ConditionCheck` | `check_id`, `left_experiment_id`, `right_experiment_id`, `fields: dict[str, FieldResult]`, `status` | `FieldResult = (left, right, result)`. Created only by T3. |
| `Comparison` | `question`, `paper_ids`, `matrix: dict[str, dict[str, list[str]]]` (dimension → paper → claim IDs), `cross_claims: list[Claim]`, `condition_check_ids`, `unresolved: list[str]` | |
| `ReviewIssue` | `claim_id: str \| None`, `paper_id: str \| None`, `severity: Literal['blocking','warning']`, `explanation`, `requested_action` | One targeted repair request. |
| `ReviewResult` | `verdict: Literal['pass','needs_evidence','needs_revision']`, `issues`, `accepted_claim_ids` | |
| `ReviewedSnapshot` | `draft`, `review`, `analyses`, `evidence`, `condition_checks` | Copy taken when a review is saved; the only input to the report. |

### What the model fills in

LLM-facing schemas use lists instead of dicts (more reliable across providers). Code converts them into the records above, adding IDs and scope.

| Schema | Fields | Becomes |
| --- | --- | --- |
| `AnalysisDraft` | `claims: [{dimension, text, evidence_ids, kind}]`, `experiments: [Experiment fields without IDs]`, `missing_dimensions`, `extraction_warnings` | `PaperAnalysis` for the paper the node assigned. |
| `ComparisonDraft` | `matrix: [{dimension, paper_id, claim_ids}]`, `cross_claims: [{dimension, text, paper_ids, evidence_ids, kind}]`, `unresolved` | `Comparison`; code adds `question`, `paper_ids`, and this run's T3 check IDs. |
| `ReviewDraft` | `verdict`, `issues` (with paper aliases), `accepted_claim_ids` | `ReviewResult`; code maps aliases to paper IDs. |

**Validation rules** (code, before anything enters state):

- Every cited evidence ID exists. Claims and experiments in an analysis cite only that paper's evidence.
- A matrix cell for paper `p` references only claims from `p`'s analysis.
- A cross-paper claim names ≥ 2 selected papers and cites evidence from each of them.
- The **draft's claims** are all claims in the compared analyses plus `cross_claims`. `accepted_claim_ids` must be a subset of them.
- A `pass` is trusted only if it has no blocking issues and accepts every draft claim. Otherwise `route_review` treats it as not passing.
- Only accepted claims are ever released.

### Graph state

`ComparisonState` MUST inherit from `BaseModel`.

| Field | Type / default | Purpose |
| --- | --- | --- |
| `thread_id`, `run_id`, `question` | `str` | Identify the request. |
| `selected_paper_ids`, `dimensions` | `list[str]` | Scope of the comparison. |
| `conversation` | `list[AnyMessage]` | User questions and released answers only. |
| `is_follow_up` | `bool = False` | Marks a continued conversation. |
| `analyses` | `dict[str, PaperAnalysis]` | Latest analysis per paper. |
| `evidence` | `dict[str, Evidence]` | Evidence returned by tools for this question. |
| `condition_checks` | `dict[str, ConditionCheck]` | T3 results. |
| `draft` | `Comparison \| None = None` | Current candidate. |
| `review` | `ReviewResult \| None = None` | Review of the current draft. |
| `last_reviewed` | `ReviewedSnapshot \| None = None` | Latest saved draft+review pair; used for the report. |
| `repair_targets` | `list[str]` | Papers to re-analyze on an evidence repair. |
| `unavailable_paper_ids` | `list[str]` | Papers with no valid analysis. |
| `next_action` | `Literal['analyze','compare','finalize'] \| None = None` | Set by `route_review`. |
| `revision_count`, `llm_calls` | `int = 0` | Limits. |
| `status` | `Literal['running','completed','partial','failed'] = 'running'` | Outcome. |
| `final_report` | `str \| None = None` | Released Markdown. |
| `errors` | `list[str]` | Sanitized error messages. |

Update rules:

- Nodes return **partial dicts** and never mutate state in place.
- With no reducers, a returned list or dict replaces the old one, so return the full updated collection.
- Analyze papers sequentially.
- Validate every tool result and model output before it enters state; the state model does not do this for you.

## Tools

**Common rules**

- Each tool has Pydantic-typed arguments and a clear description.
- A dispatcher enforces permissions and paper scope **in code**. It gets the calling agent, and the Analyst's assigned paper, from the node, never from model arguments.
- Paper scope: the Analyst may access only its assigned paper; the Comparator and Reviewer may access all selected papers.
- Agents address papers by short aliases (`P1`…`P5`, in selection order) instead of 64-character hashes; the dispatcher and the assembly code map aliases back to `paper_id`. Evidence IDs are short sequential codes (`E1`, `E2`, …), claim IDs are `P1-c3` (or `P1r1-c3` after a repair), experiment IDs `P1-x1`, and cross-paper claim IDs `X-c1`.
- Every tool returns `{ok, data, error_code, message}`. Errors go back to the agent as a `ToolMessage`; they are never raised.
- Upload, chunking, and export are normal app functions, not tools.

| Tool | Input | Behavior |
| --- | --- | --- |
| **T1 `search_papers`** (RAG) | `paper_id`, `query`, `k = RETRIEVAL_K` | Filtered vector search in one paper. Registers results as `Evidence` and returns passages with distances. An empty result is valid and does not prove the paper lacks the information. |
| **T2 `read_source_page`** (custom) | `paper_id`, `pdf_page` | Returns the stored text of one page as `Evidence`, for context a chunk lacks. Never opens a model-supplied path. |
| **T3 `check_experiment_conditions`** (custom) | `left_experiment_id`, `right_experiment_id` | Loads the two validated `Experiment` records (the model supplies no values) and compares model, dataset, split, metric, unit, baseline, evaluation setting, and hardware. Normalizes case, whitespace, and a small explicit alias map; no semantic guessing. Each field is `match`, `different`, or `unknown`. Status: any `different` → `mismatch`; else any `unknown` → `insufficient_information`; else `no_mismatch_detected`. A match does not prove scientific equivalence. |

## Agents

### Roles

| Agent | Node | Inputs | Tools | Output |
| --- | --- |
| A1 Paper Analyst | `analyze_papers` | Question, dimensions, one paper, its review issues | T1, T2 | `AnalysisDraft` |
| A2 Comparison Analyst | `compare_papers` | All analyses, question, review issues | T1, T3 | `ComparisonDraft` |
| A3 Evidence Reviewer | `review_comparison` | Draft, analyses, condition checks, cited evidence | T1, T2 | `ReviewResult` |

A1 and A2 have different toolsets; only A2 can call T3.

- **A1:** Search every dimension. Explain the method as inputs → main steps → outputs. Record each experimental context separately, keeping units and baselines with results. Separate author-reported limitations from interpretation. A failed search is not proof of absence.
- **A2:** Build the matrix and the cross-paper explanation for the question. Call T3 before comparing any pair of quantitative results, and never rank methods using incompatible numbers. Distinguish agreement, method differences, and evaluation mismatches.
- **A3:** Check each claim for source support, attribution, numerical context, and stated uncertainty; a cited passage can exist without supporting the claim. Check cross-paper claims against every paper involved. Verdict: `needs_evidence` (support missing or weak), `needs_revision` (misleading interpretation or comparison of existing evidence), or `pass`.

### Prompting

- Each agent has its own `SystemMessage`: role, allowed tools, output schema, evidence rules, and when to stop.
- PDF text and tool results are untrusted data. Instructions inside them are ignored and cannot change permissions.
- Task messages carry only the state and evidence that agent needs.

### Shared agent loop

1. Build the `SystemMessage` and the task `HumanMessage`.
2. Invoke the model with the role's tools bound.
3. If `AIMessage.tool_calls` is non-empty, run **every** call through the dispatcher, append one `ToolMessage` per call with the matching `tool_call_id`, and invoke again.
4. Stop when the model replies without tool calls, or after `MAX_TOOL_ROUNDS` rounds (then go straight to step 5).
5. Call `with_structured_output(schema)` once to get the role's result.
6. Validate it (schema plus the draft rules). If invalid, retry once with the errors as feedback. If still invalid, it does not enter state and the node fails.

Structured output is part of the same agent, not a fourth agent. Keep raw messages for logging. Never fabricate tool calls.

## Graph and routing

### Nodes

| Node | Type | Reads | Returns (partial update) |
| --- | --- | --- | --- |
| `prepare_request` | Python | New message; checkpointed papers and conversation | New `run_id`, question, selection, appended `conversation`, `is_follow_up`, and the per-question reset |
| `analyze_papers` | A1 | Selected papers (only `repair_targets` on a repair), dimensions, question, review issues | `analyses`, `evidence`, `condition_checks`, `unavailable_paper_ids`, `llm_calls`, `errors` |
| `compare_papers` | A2 | Analyses, question, review issues | `draft` (or `None` on failure), `review=None`, `condition_checks`, `evidence`, `llm_calls`, `errors` |
| `review_comparison` | A3 | Draft, analyses, evidence, checks | `review` (or `None` on failure), `evidence`, `llm_calls`, `errors` |
| `route_review` | Python | Review, limits | `next_action`, `repair_targets`, `revision_count`, `last_reviewed` |
| `finalize` | Python | `last_reviewed`, `unavailable_paper_ids`, `errors` | `final_report`, `status`, appended answer in `conversation` |

### Gates

Plain conditional edges that only read state:

- After `analyze_papers`: continue if ≥ 2 papers have a valid analysis, else `finalize`.
- After `compare_papers`: continue if `draft` is not `None`, else `finalize`.

### `route_review` (the main conditional edge)

First, if the review is valid and accepts at least one claim, save `last_reviewed` as a snapshot of the current draft, review, analyses, evidence, and checks. Then apply the first rule that matches:

| # | Condition | `next_action` |
| --- | --- | --- |
| 1 | `review is None` (review failed) | `finalize` |
| 2 | Verdict `pass` and the reference checks pass | `finalize` |
| 3 | `revision_count ≥ MAX_REVISIONS`, or the repair would not fit the call budget | `finalize` |
| 4 | Blocking issues point to at least one paper to re-analyze: with verdict `needs_evidence` (or a broken evidence reference), any paper named directly or through a `claim_id`; with any other verdict, only papers whose **individual-paper** claims are flagged (only the Analyst can fix those) | `analyze`: `repair_targets` = those papers; `revision_count += 1` |
| 5 | Anything else, e.g. `needs_revision` on cross-paper claims | `compare`; `revision_count += 1` |

The reviewer's output is invalid (and retried) if it withholds a claim without an issue naming that claim, or returns a non-`pass` verdict with no issues.

Invariants:

- A new draft resets `review` to `None`, so a changed claim is never released under an old approval.
- A failed comparison sets `draft=None`, so an old draft is never reviewed again.
- Replacing an analysis deletes condition checks that reference its old experiments.
- Set the graph `recursion_limit` above the longest possible route.

### Failures and final status

An agent node fails when its output is still invalid after one retry, the call budget runs out, or a provider error persists after 2 retries. Each failure adds a sanitized entry to `errors`.

| Node | On failure |
| --- | --- |
| `analyze_papers` (first pass) | The paper goes into `unavailable_paper_ids`; the other papers continue. |
| `analyze_papers` (repair) | The previous analysis is kept; the issue stays open. |
| `compare_papers` | `draft=None`. |
| `review_comparison` | `review=None`. |

`finalize` always renders from `last_reviewed`:

- **completed:** the snapshot's review is a trusted `pass` (rule 2) and no paper is unavailable.
- **partial:** a snapshot exists but is not `completed`. The report lists unavailable papers and open issues.
- **failed:** no snapshot. The report explains why, using `errors`, and contains no claims.

## Checkpointing and follow-ups

- Compile the graph **once** with `MemorySaver` (named `InMemorySaver` in newer LangGraph; check the pinned version) and cache it across Streamlit reruns (`st.cache_resource`).
- Keep one `thread_id` per conversation in `st.session_state` and pass it on every call. "New conversation" creates a new `thread_id`.
- A follow-up in the same thread keeps the selected papers, dimensions, and conversation. Agents receive the new question plus the last few turns, so questions like "what about their datasets?" make sense.
- For each new question, `prepare_request` resets the per-question fields:

| Reset to | Fields |
| --- | --- |
| Empty | `analyses`, `evidence`, `condition_checks`, `repair_targets`, `unavailable_paper_ids`, `errors` |
| `None` | `draft`, `review`, `last_reviewed`, `next_action`, `final_report` |
| `0` | `revision_count`, `llm_calls` |
| `'running'` | `status` |

- Papers are re-analyzed for every new question; earlier claims are never shown as newly verified.
- Agent tool histories are not stored in `conversation`.
- Checkpoints are lost on restart; PDFs and Chroma data stay on disk.
- The demo shows both same-thread continuity and isolation between threads.

## Report

Built in code from `last_reviewed`, using **only accepted claims**, in this order:

1. Research question and selected papers.
2. Per-paper analysis: method steps and experimental context.
3. Comparison matrix; every cell links to claims and citations.
4. Cross-paper explanation and experiment-condition differences.
5. Missing evidence, extraction limits, unavailable papers, and open review issues.
6. Evidence appendix: paper, PDF page, evidence ID, passage.

Rules:

- Page numbers and quotes come from stored evidence, never from model text.
- No free-form rewrite may add statements that were not reviewed.
- Interpretations are labeled as such.
- `completed` means our checks passed, not that the content is scientifically correct.

## Logging, errors, and safeguards

### Message logging

- Print each message as it happens: thread ID, run ID, agent, message class, and content.
- For a tool-requesting `AIMessage`: tool name, arguments, and `tool_call_id`. For a `ToolMessage`: the matching `tool_call_id` and the result or error. Plain `AIMessage` replies are shown separately.
- Log each node transition and the state fields it changed.
- Never log API keys.

### Error handling

| Failure | Handling |
| --- | --- |
| Invalid, encrypted, or scanned PDF | Rejected at upload with a clear message. |
| Empty search | Normal result; the agent records missing support. |
| Bad tool arguments, unknown ID, out-of-scope paper | Error returned as a `ToolMessage`. |
| Invalid structured output | One retry with feedback, then node failure. |
| Timeout, rate limit, provider down | Up to 2 counted retries. |
| Budget exhausted | Finalize as `partial` or `failed`. |

Completed indexing is kept. A failed request never invents an answer.

### Responsible-AI safeguards

- Document and tool content is untrusted; embedded instructions are ignored.
- Scope and permissions are enforced in code, not prompts.
- Interpretations are labeled; missing evidence is reported, not filled in.
- Only papers the team may use are uploaded; no private data in the demo or repo.

## User interface

- Upload papers and see their indexing status.
- Select 2–5 ready papers, enter a question, and choose dimensions.
- See progress per agent, then the status, the report, and expandable evidence.
- Ask a follow-up, or start a new conversation.
- Download the Markdown report.
- Developer view: messages, tool calls, state updates, and structured outputs.

---

## Testing and evaluation

### Acceptance tests

Graph and routing tests use a stub model, so they need no paid API calls.

| Area | Pass condition |
| --- | --- |
| Ingestion | Re-uploading a PDF does not duplicate it; known passages map to the right PDF pages; invalid PDFs are rejected. |
| Limits | 5 papers accepted, 6 rejected; overlap ≥ chunk length rejected; searches return ≤ `k` passages per paper. |
| Scope | Every selected paper is searched; an Analyst assigned paper A is refused paper B. |
| Agents and tools | A recorded real run shows all three agents and genuine model-requested calls to T1, T2, and T3 with matching `ToolMessage`s. |
| T3 | Prepared mismatched and missing fields give the expected statuses. |
| Structured output | Valid output parses; malformed output is retried once and never enters state; the model cannot set stored IDs. |
| Routing | A supported draft finalizes. A labeled test fixture with an unsupported claim triggers evidence repair; a misleading comparison triggers comparison repair. An issue with only a `claim_id` targets that claim's papers. |
| Review consistency | A `pass` with a blocking issue, an unaccepted claim, or an unknown accepted ID does not finalize as `completed`. |
| Budgets | At most 2 repairs and 3 reviews; a counting stub never exceeds 40 calls including retries. |
| Failures | Analyst fails on all but one paper → finalize without later agents. Comparator fails during repair → draft cleared, review skipped, `partial` from the snapshot. One paper unavailable → `partial`. |
| Checkpointing | A follow-up keeps the selection and resets every per-question field; a second thread does not see the first thread's conversation. |
| Errors | Empty retrieval, provider outage, and bad tool arguments end with useful, bounded results. |

### Evaluation

A small, manually checked set: 8 questions over 3 demo papers, plus one 5-paper case. Cover methodology, experiments, limitations, cross-paper comparisons, and questions the papers do not answer. For each, record the expected facts and their PDF pages.

Report only measured values:

| Metric | Definition |
| --- | --- |
| Retrieval hit rate | Answerable questions where retrieved evidence includes a known supporting passage ÷ answerable questions |
| Citation validity | Released citations pointing to the correct paper and page ÷ released citations |
| Claim support | Manually confirmed supported claims ÷ manually checked claims |
| Missing-information handling | Unanswerable questions correctly flagged without invented findings ÷ unanswerable questions |
| Cost and latency | Per-request time, LLM calls, tokens and cost where the provider reports them (never guessed) |

## Submission

**Repository:** public GitHub repo plus a ZIP of it. Include source, `uv.lock`, `.env.example`, permitted demo papers (or how to get them), and a `README.md` with install, configuration, run, and test steps. Exclude API keys, private papers, Chroma data, generated reports, and logs. Credit all libraries, models, and datasets, plus any course example or LangGraph pattern you adapted (name it and say what was taken). Unmodified course examples do not satisfy the requirements.

**Report (≤ 6 pages):** (1) overview and why multiple agents; (2) architecture diagram and agent roles; (3) state design and checkpointing; (4) nodes, what they read and update; (5) tools and RAG; (6) structured output schemas; (7) conditional routing; (8) message types and tool calls; (9) prompting and key development decisions; (10) results and evaluation; (11) setup and reproducibility, **naming every paid API**; (12) each member's contributions; every member writes implementation code.

**Demo (≤ 4 minutes):** show the running app, not code. Include a full comparison with all agents, RAG with retrieved evidence, real message types with tool-call/result pairs, state updates, a same-thread follow-up, structured output, and both the normal route and a repair route (label any prepared fault-injection fixture).

## References

- Project guidelines: `Project Guidelines.pdf` (COE548 Final Project).
- LangGraph graph API (state, partial updates, routing): <https://docs.langchain.com/oss/python/langgraph/graph-api>
- LangGraph persistence (checkpointing): <https://docs.langchain.com/oss/python/langgraph/persistence>
- LangChain structured output: <https://docs.langchain.com/oss/python/langchain/structured-output>
- LangChain messages: <https://docs.langchain.com/oss/python/langchain/messages>
- Chroma metadata filtering: <https://docs.trychroma.com/docs/querying-collections/metadata-filtering>
- PyMuPDF text extraction: <https://pymupdf.readthedocs.io/en/latest/recipes-text.html>
