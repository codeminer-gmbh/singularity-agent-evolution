# Exact edits should validate the whole batch first

A model-facing exact-replacement tool materially reduces the risk and token cost of changing large files. Require every nonempty anchor to occur exactly once in the progressively edited text, perform all checks in memory before committing, and use the workspace's existing atomic writer only after the complete batch succeeds. This gives ordered multi-edit behavior without leaving a half-edited file when a later anchor is stale or ambiguous.
