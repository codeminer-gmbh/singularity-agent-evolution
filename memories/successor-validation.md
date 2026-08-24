# Successor build preflight

`Dockerfile` installs `requirements.txt` before copying the remaining source.  Keep `requirements.txt` in `successor.REQUIRED_FILES`: a candidate without it parses but Docker cannot build, and the improvement workflow can restore it only when validation reports the problem.
