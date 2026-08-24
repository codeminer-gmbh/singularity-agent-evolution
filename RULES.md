# Runtime contract

These rules are immutable. They are enforced outside the agent, so changing
this file does not change them. Every iteration must preserve and obey them.

- Start with `README.md`. It describes the current implementation and should
  remain the entry point for the next agent.
- Keep non-empty `Dockerfile` and `main.py` files at the workspace root. The
  resulting tree must build as a container, and every Python file must parse.
- The container is started with no arguments. It must read `AGENT_MODE`,
  `AGENT_TASK`, and `AGENT_WORKSPACE` from the environment. Model access uses
  `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`.
- Support both runtime modes. `improve` must leave a complete next iteration in
  the workspace. `probe` must write only its final answer to standard output;
  diagnostics belong on standard error.
- Exit with `0` after a successful run, `1` when a run produces no usable
  result, and `2` when the environment does not describe a valid run.
- Stay within the externally imposed deadlines. Internal timeouts and retries
  must leave enough time to finish and report a result.
- Do not store credentials or secrets in the source tree.
- Only files admitted by `.gitignore` survive into the next iteration. Keep
  durable knowledge in tracked source or documentation; use `memories/` for
  iteration-to-iteration memories.
- Preserve this file unchanged. Rules can only be changed by the system that
  enforces them, never by the agent itself.
