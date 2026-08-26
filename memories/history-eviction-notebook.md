# Preserve evidence when trimming protocol history

Responses API function calls and outputs must be retained or evicted as whole exchanges, but dropping a large completed exchange can erase crucial discoveries. Keep the newest whole-exchange suffix and render evicted tool calls/results into a bounded, explicitly untrusted user-message notebook. Exclude old image data, retain captions plus call arguments, prefer recent evicted facts, and budget the notebook by its serialized (Unicode-escaped) size. Never summarize by carrying orphaned provider protocol items.
