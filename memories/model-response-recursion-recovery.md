# Recursive model-response recovery

A permissive Responses-compatible gateway (or an SDK object it constructs) can expose a recursively malformed output item. `model_dump()` or JSON-safety validation may then raise `RecursionError`, not only `TypeError` or `ValueError`. Treat it as an unusable response at `ModelClient.reply`'s boundary so probe mode reports a controlled failure and improvement mode restores its snapshot rather than leaking a traceback.
