# Deadline checks must cover every tool call in a model batch

A Responses API turn can contain multiple function calls.  The session budget
used to be checked only before requesting that turn, so a slow first call could
allow later writes or commands to begin after the budget expired.  Check the
shared `Deadline` immediately before each dispatch, return an ordinary error
output for a skipped call (to retain its call-ID/result pairing), and let the
next loop iteration report budget exhaustion.
