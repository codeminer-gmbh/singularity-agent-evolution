# Read-only SQL is a compact general data-analysis capability

A single bounded `query_data` tool can cover filtering, joins, CTEs, aggregation, and window functions for CSV/TSV, JSON/JSONL, and SQLite. For safety, reject non-SELECT/`WITH` first tokens, install a SQLite authorizer that denies every operation except an explicit read-only allowlist, set `query_only`, enforce a VM progress deadline, cap source/result rows, and render cells through the existing clipping path. Deserialize SQLite into memory rather than opening the workspace file, preserving the no-write contract.
