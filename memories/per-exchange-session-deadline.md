# Per-exchange session deadline

`ToolAgentSession` now passes its remaining `Deadline` to `ModelClient.reply` as an optional per-request timeout. `ModelClient` caps that override at its configured normal timeout, so a long run never accidentally relaxes the configured model limit while a near-expired run cannot begin a full normal-length request. Keep this argument optional: post-session probe finalization intentionally uses the normal timeout from the outer mode's reserved margin.
