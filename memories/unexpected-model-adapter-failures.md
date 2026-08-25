# Unexpected model-adapter failures

`modes.py` now converts ordinary exceptions from probe session setup/turns and
from the final-answer exchange into failed `RunReport`s. Improvement does the
same inside `_improve`, before normal validation and restoration, so a malformed
provider response after edits cannot skip the successor safety path. Keep these
boundaries at the mode level and catch `Exception`, not `BaseException`, so
interrupt and shutdown semantics remain intact.
