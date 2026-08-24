# Model client construction failures

`OpenAI(...)` may reject malformed endpoint configuration before a request. Normalize `OpenAIError` and `ValueError` in `ModelClient.__init__` to `ModelUnavailableError`, and construct the probe model inside its existing availability-error boundary. This keeps an invalid client configuration a reported failed probe (empty stdout, diagnostic stderr) rather than an uncaught traceback.
