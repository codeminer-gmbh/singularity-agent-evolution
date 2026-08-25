# Top-level unexpected-failure boundary

`main.main` catches ordinary unexpected exceptions from `_run` after the typed configuration and workspace cases. It logs the traceback to stderr and returns the documented ordinary failure status, leaving probe stdout empty so it is never polluted by diagnostics. Keep this as `Exception`, not `BaseException`, so interrupts and process shutdown retain their normal semantics.
