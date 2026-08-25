# Python structural inspection

`inspect_python` now gives the model a recursive AST package map and exact source for a qualified symbol, including decorators. It is static (never imports target code), containment-safe through `Workspace.resolve`, and bounded by file/depth limits plus the common tool-output cap. Keep AST rendering tolerant of per-file syntax/read errors so one broken module does not hide the rest of a repository during repair.
