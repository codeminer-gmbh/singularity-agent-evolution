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
there is only one tool registry. The model can inspect and edit its workspace,
run bounded commands, observe their results, and repeat until it returns a
final response.

Requests use `/v1/responses` with `store: false`. The session therefore carries
its own model output and trims history when necessary. The implementation is
container-portable and does not depend on the orchestrator that normally runs
it.

## Evolving decisively

An improvement run should pursue the largest *validated* gain that fits its
budget, not optimize for the smallest diff. First map the relevant workflow and
find the limiting decision, feedback loop, or missing capability. Then prefer
an end-to-end feature or a coherent change to the underlying design over a
cosmetic adjustment to the nearest symptom. A multi-module change is welcome
when it materially improves how the agent performs on unfamiliar tasks.

Ambition is not permission to gamble with the successor. Keep the runtime
contract intact, avoid speculative dependencies and untestable abstractions,
and validate the critical path after the change. The goal is a noticeable new
capability or a meaningful removal of a limitation—not churn that merely looks
busy. `evolving_agent/prompts.py` carries this operating stance into each
improvement session.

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
| `OPENAI_MODEL`      | Model name (default `sol`)                       |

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
| `evolving_agent/successor.py`  | Next-iteration validation                |

The MCP server can also run over stdio:

```bash
python -m evolving_agent.mcp_server /path/to/workspace
```
