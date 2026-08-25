# Deep provider response recursion

OpenAI-compatible gateways can return arbitrarily deep JSON-like output. `json.dumps` or `model_dump` may then raise `RecursionError`, which must be translated at the `ModelClient.reply` boundary into `ModelUnavailableError`; otherwise a malformed response bypasses normal probe/improvement recovery. The request-creation boundary should use the same treatment for recursive input validation.
