## Deadline handling in a batched tool reply

`ToolAgentSession` now checks its deadline between individual tool calls from one model reply.  It emits a matching `function_call_output` containing a time-budget error for each skipped call instead of starting post-deadline writes or leaving an orphaned function call in Responses history.  Keep this pairing invariant if changing history or batching behavior.
