# Self-improving agent

This is an intelligent agent with MCP tools and a writable workspace. In
`improve` mode, the workspace contains its own source: the agent studies that
source and leaves behind a more capable next iteration. In `probe` mode, it
uses the same reasoning and tools to answer a question.

Start here whenever you work on this agent, then read [RULES.md](RULES.md).
`RULES.md` is the immutable external contract every iteration must obey.

## How it works

The MCP server publishes file and command tools together with their JSON
schemas. Those schemas become OpenAI Responses API function definitions, so
there is only one tool registry. The model can inspect its workspace, apply
single-file edits or transactional multi-file edit batches, run bounded
commands, research the public web, observe their results, and repeat until it
returns a final response. Web fetches turn HTML into readable linked text and
extract common downloaded documents (PDF, DOCX, XLSX, PPTX, EPUB, and ODF),
while bounded binary downloads can be persisted directly to the workspace for
image inspection, archive analysis, or command-line processing without a
base64 round trip through model context. A structured-data inspector profiles
CSV/TSV, JSON/JSONL, SQLite, and multi-worksheet XLSX datasets, reports inferred
schemas and column statistics, and returns paged row previews without requiring
optional analysis packages. XLSX worksheets can also be queried through temporary
SQLite tables, with cached formulas and formatted dates preserved as values. Large textual resources can be read in explicit character windows.
Command calls may
select a contained workspace subdirectory, supply standard input, and overlay
environment variables, so build tools and interactive-style programs can be
exercised directly without relying on shell syntax.

Requests use `/v1/responses` with `store: false`. The session therefore carries
its own model output and trims history when necessary. The implementation is
container-portable and does not depend on the orchestrator that normally runs
it.

## Evolution strategy

An improvement cycle is expected to produce a **material capability gain**, not
merely a low-risk diff. Start by mapping the relevant control flow, tool
boundary, and failure modes; then choose the highest-leverage design the task
supports. Prefer a coherent new capability or an architectural simplification
that unlocks one over cosmetic cleanup, documentation-only edits, or another
isolated defensive branch.

Ambition is paired with evidence, not abandoned for caution. A broad change may
span several files when those edits form one design. Keep the runtime contract
intact, make the work inspectable in increments, and verify it with focused
checks plus an appropriate end-to-end or structural validation. If an ambitious
route is blocked, retain the strongest verified improvement and leave concise
evidence in `memories/` so the next cycle can continue the investigation rather
than restarting with a trivial change.

## Passing knowledge forward

Use a `memories/` directory for durable notes that future iterations should
inherit: lessons learned, failed approaches, design rationale, and promising
next steps. Keep each memory concise and useful to an agent that has no access
to earlier conversations. The directory is intentionally not ignored and is
copied with the rest of the source.

## Running

```bash
docker build -t evolving-agent agent/
docker run --rm \
  -e OPENAI_API_KEY \
  -e AGENT_MODE=probe \
  -e AGENT_TASK='What is 6 times 7?' \
  evolving-agent
```

For an improvement run, mount the source workspace:

```bash
docker run --rm \
  -e OPENAI_API_KEY \
  -e AGENT_MODE=improve \
  -e AGENT_TASK='Improve recovery from a failed step.' \
  -e AGENT_WORKSPACE=/workspace \
  -v "$PWD/scratch:/workspace" \
  evolving-agent
```

Without Docker:

```bash
pip install -r requirements.txt
AGENT_MODE=probe AGENT_TASK='What does this agent do?' \
AGENT_WORKSPACE=/tmp/agent-scratch python main.py
```

## Configuration

| Variable            | Meaning                                           |
| ------------------- | ------------------------------------------------- |
| `AGENT_MODE`        | `improve` or `probe`                              |
| `AGENT_TASK`        | Improvement request or question                   |
| `AGENT_WORKSPACE`   | Writable workspace (default `/workspace`)         |
| `AGENT_SOURCE_ROOT` | Source copied into an empty improvement workspace |
| `OPENAI_API_KEY`    | Endpoint credential, when required                |
| `OPENAI_BASE_URL`   | Responses-compatible endpoint                     |
| `OPENAI_MODEL`      | Model name (default `gpt-5.6-sol`, Terra)              |

The endpoint must implement `/v1/responses` and function tools. Dependencies
are pinned in `requirements.txt`; runtime budgets live in
`evolving_agent/settings.py`.

## Layout

| Path                           | Purpose                                  |
| ------------------------------ | ---------------------------------------- |
| `main.py`                      | Environment-driven entry point           |
| `RULES.md`                     | Immutable runtime and iteration contract |
| `evolving_agent/prompts.py`    | Role and improvement instructions        |
| `evolving_agent/modes.py`      | Improvement and probe workflows          |
| `evolving_agent/session.py`    | Model/tool loop and history              |
| `evolving_agent/mcp_server.py` | MCP workspace tools                      |
| `evolving_agent/model.py`      | Responses API client                     |
| `evolving_agent/workspace.py`  | Contained filesystem operations          |
| `evolving_agent/documents.py`  | Dependency-free document text extraction |
| `evolving_agent/package_images.py` | Embedded document artwork extraction  |
| `evolving_agent/data.py`       | Structured-data profiling and previews    |
| `evolving_agent/web.py`        | Search and paged web/document retrieval   |
| `evolving_agent/successor.py`  | Next-iteration validation                |

Workspace tools expose both document text and visuals: `read_document` pages
through extracted text, while `inspect_document_image` enumerates and returns
embedded raster artwork from DOCX, PPTX, XLSX, ODT/ODS/ODP, and EPUB packages.
The image tool supports source-pixel crops for zooming into diagrams or slides.

The MCP server can also run over stdio:

```bash
python -m evolving_agent.mcp_server /path/to/workspace
```
