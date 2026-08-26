# Structured data inspection

The dependency-free `inspect_data` MCP tool profiles workspace CSV/TSV, JSON/JSONL, and SQLite files with bounded reads, inferred schemas/statistics, pagination, and read-only SQLite access. Keep the public row limit aligned with its JSON schema (100) and render missing delimited cells as `NULL`, consistent with profiling. This provides a safer first step than ad hoc Python for unfamiliar datasets.
