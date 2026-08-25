# Search result links are untrusted

HTML returned by a search backend is external input, not a trusted URL list. Validate both ordinary and decoded redirect targets before publishing them to the model; reject relative and non-HTTP(S) links. Match backend hostnames on exact label boundaries (`host == domain` or `.domain` suffix), not a bare suffix that also accepts attacker-controlled lookalikes.
