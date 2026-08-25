# Transactional multi-file edits

`apply_edits` in `WorkspaceTools` preflights and stages up to 50 exact replacements in memory before committing. It supports sequential edits to one file and rolls back already-written files if a later atomic replacement fails, eliminating the common half-applied refactor failure mode. Keep commits routed through `workspace._replace_text_atomically` so containment, UTF-8 checks, byte limits, mode preservation, and rollback behavior remain centralized.
