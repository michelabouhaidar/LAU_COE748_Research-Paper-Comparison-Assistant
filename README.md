# Research Paper Comparison Assistant

COE548 final project: a multi-agent LLM system built with **LangChain** and **LangGraph** that compares 2–5 uploaded research papers for a research question. It explains each paper, compares methods and experiments, and links every released claim to the source passage and PDF page it came from.

## How it works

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

| Agent | Tools | Structured output |
| --- | --- | --- |
| Paper Analyst (one run per paper) | `search_papers` (RAG), `read_source_page` | `AnalysisDraft` → `PaperAnalysis` |
| Comparison Analyst | `search_papers` (RAG), `check_experiment_conditions` | `ComparisonDraft` → `Comparison` |
| Evidence Reviewer | `search_papers` (RAG), `read_source_page` | `ReviewDraft` → `ReviewResult` |

- **RAG:** PDF pages are chunked (chunks never cross pages), embedded, and stored in Chroma. Every search is filtered to one paper in code.
- **Tools:** a dispatcher enforces role permissions and paper scope independently of model arguments. Errors go back to the agent as `ToolMessage`s.
- **State:** `ComparisonState` (Pydantic `BaseModel`); nodes return partial updates; `MemorySaver` keeps each conversation thread, so follow-ups reuse the selected papers.
- **Review routing:** the reviewer's verdict sends work back for targeted re-analysis or re-comparison, bounded by `MAX_REVISIONS` and the `MAX_LLM_CALLS` budget. Only claims the reviewer accepted are released.
- **Message inspection:** every `SystemMessage`, `HumanMessage`, `AIMessage` (plain or tool-requesting) and `ToolMessage` is printed to the console with tool names, arguments, and `tool_call_id`s, and shown in the UI's developer view.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 automatically) and a Google Gemini API key.

```powershell
uv sync
```

Activate the virtual environment that `uv sync` created (do this in every new terminal):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux: `source .venv/bin/activate`.

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY`. The other settings (model names, `DATA_DIR`, limits) have working defaults, listed in `.env.example`.

Data: no papers are shipped with the repository. Use any text-based research PDFs (for example from arXiv; scanned PDFs without a text layer are rejected). Uploaded papers, their extracted text and the Chroma index are stored under `DATA_DIR` (default `data/`, git-ignored) and created on first run. To start over, stop the app and delete that folder.

## Run

Web UI, with the virtual environment active:

```powershell
python -m streamlit run app.py
```

Starting it through `python -m` avoids the `streamlit.exe` launcher, which Windows Application Control can block. Stop the app with `Ctrl+C`.

1. Upload text-based PDFs in the left panel and click **Add**.
2. Select 2–5 papers and click **Compare**. The question is optional: without one, the papers are compared on the selected dimensions (open **Dimensions** to change them). A question narrows the comparison, e.g. "Are their accuracy results comparable?".
3. Results have five tabs:
   - **Report**: the comparison, downloadable as Markdown. Claim IDs are hidden; **Show claim IDs** reveals them.
   - **Sources**: each claim with its source passages and PDF pages (withheld claims on request).
   - **Workflow**: the graph with the path this run took highlighted, the router's decisions, one row per step (agent, model calls, tool calls, state fields written), and every tool call with its arguments, `tool_call_id` and result.
   - **Messages**: every message labelled `agent | message type | tool`, with filters by type, agent and tool.
   - **State**: MemorySaver checkpoints for the run, the state update of each node, every structured output (including ones rejected by validation), and the final state.
4. Ask a follow-up in the box at the bottom (same thread, same papers), or click **New comparison** to start a new thread.

Every message and tool call is also printed to the console while the app runs.

## Project layout

```
app.py                     Streamlit UI (thin layer)
src/project/
  config.py                validated settings
  models.py                records, LLM-facing draft schemas, ComparisonState
  ingestion.py             PDF validation, page text, chunking, Chroma indexing and search
  tools.py                 T1 search_papers, T2 read_source_page, T3 check_experiment_conditions, dispatcher
  agents.py                shared bounded tool loop, call budget, the three agent roles
  prompts/                 one system prompt per agent
  graph.py                 LangGraph nodes, gates, review routing, MemorySaver
  reporting.py             deterministic checks, release filtering, Markdown report
  logging_utils.py         message and event logging
  runtime.py               provider clients and selection validation
```

Runtime data (`data/`: PDFs, page text, Chroma) is not committed.

## Paid APIs

- **Google Gemini API** (`langchain-google-genai`): chat model `LLM_MODEL` for all three agents and embedding model `EMBEDDING_MODEL` for RAG. Usage is billed by Google according to your key's plan (a free tier may apply). A typical two-paper question uses about 11 LLM calls; the hard limit per question is `MAX_LLM_CALLS` (default 40).

## Attribution

Libraries: LangChain, LangGraph, langchain-google-genai, Chroma, PyMuPDF, Pydantic / pydantic-settings, python-dotenv, Streamlit. Models: Google Gemini (chat and embeddings).

Patterns followed from documentation (not copied code): LangGraph `StateGraph` with a Pydantic state, conditional edges, and `MemorySaver` checkpointing ([graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [persistence](https://docs.langchain.com/oss/python/langgraph/persistence)); LangChain tool calling, `ToolMessage`s, and `with_structured_output` ([messages](https://docs.langchain.com/oss/python/langchain/messages), [structured output](https://docs.langchain.com/oss/python/langchain/structured-output)); Chroma metadata filtering.

## Limitations

- Text-based English PDFs only; no OCR. Figures, equations, and complex tables may be lost in extraction; the report then says so.
- `completed` means the implemented checks passed, not that the content is scientifically correct.
- Conversation checkpoints live in memory and are lost when the app restarts; uploaded papers and the index persist on disk.
