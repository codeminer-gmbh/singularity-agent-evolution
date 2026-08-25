# Normalize ordinary model-adapter failures

The OpenAI SDK and compatible gateway hooks are a dependency boundary: their construction, request call, response properties, and `model_dump()` can raise ordinary exceptions beyond the SDK's documented error classes. `ModelClient` must translate those to `ModelUnavailableError` (but not catch `BaseException`) so modes retain their probe-report/improvement-rollback recovery path and malformed output cannot trigger tools. A focused fake client that raises `RuntimeError` at `responses.create` or from `model_dump` verifies this boundary.
