# Probe finalization context

A probe that reaches its tool-step or time bound still performs a no-tools final model call. `SessionOutcome.conversation` now carries the same bounded, protocol-valid history used by the session, and `_final_answer` uses it. Preserve this continuity: a fresh final prompt discards tool evidence and produces materially weaker answers. The empty-history fallback exists for custom/older outcome producers.
