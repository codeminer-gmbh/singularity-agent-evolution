# Workspace discovery must be resumable

A fixed first-N workspace listing silently makes files after the cap unreachable by discovery. `Workspace.list_entries` and `list_files` now support `path`, basename glob `pattern`, `offset`, and `limit`, with explicit continuation metadata. Keep the opening listing's truncation notice and test pagination for non-overlap and reachability; do not regress to slicing `entries()` without telling the model.
