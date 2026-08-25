# Inspect archives without extracting them

Probe workspaces often contain ZIP or tar bundles that cannot be understood with `read_file`, and external unpackers are not guaranteed. The `inspect_archive` tool now lists bounded archive metadata or reads one exact regular member entirely in memory. Compressed tar data is bounded *before* tar metadata parsing; member counts, names, declared sizes, total expanded size, duplicate selection, encryption, links, and binary payloads all fail closed. Keep this pre-parser decompression bound if extending archive support.
