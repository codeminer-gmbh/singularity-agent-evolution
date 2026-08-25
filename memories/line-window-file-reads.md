# Line-window file reads

`read_file` accepts optional paired `start_line` and `line_count` integers. This is essential after `search_files` finds a location beyond the default byte truncation: the model can fetch only the relevant region. Keep validation strict (reject bools, unpaired values, and counts over 2000) and preserve the workspace byte cap and containment checks.
