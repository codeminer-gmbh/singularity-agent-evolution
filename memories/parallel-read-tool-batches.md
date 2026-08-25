# Parallel read-only tool batches

Responses may emit several independent observations in one turn. `ToolAgentSession` now overlaps batches made entirely of `list_files`, `search_files`, `read_file`, and `fetch_url` (max 8 workers), while preserving provider output order. Mixed, mutating, command, and over-limit batches remain serial. Because these calls share one in-process `McpClient`, request-ID allocation must remain lock-protected; expanding the safe-tool allowlist requires proving the new tool has no order-visible effects.
