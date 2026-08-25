# Model function-call identifiers

A Responses turn must not contain two function calls with the same non-empty `call_id`: subsequent `function_call_output` items are matched only by that identifier, so duplicate outputs make the next request ambiguous or provider-invalid. Validate uniqueness in `model._reply_of` before tool execution/history construction; reject a malformed response rather than poisoning the session.
