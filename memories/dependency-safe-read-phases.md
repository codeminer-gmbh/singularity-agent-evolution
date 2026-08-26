# Dependency-safe read phases

A model turn may mix reads and mutations. Do not serialize the entire turn: partition it into maximal runs of known read-only tools and execute each run concurrently, while treating every command/mutation as an ordering fence. Preserve provider output order and enforce the call cap before classifying a run. Keep `_READ_ONLY_TOOLS` synchronized when publishing new non-mutating tools; otherwise capability silently loses concurrency.
