# Command execution context

`run_command` supports a contained workspace-relative `cwd`, literal UTF-8 `stdin`, and string-to-string environment overlays. Keep validation in the tool adapter (including env names) and process mechanics in `CommandRunner`; stream stdin from a daemon thread so large input cannot deadlock against simultaneous stdout/stderr. Preserve inherited environment by overlaying rather than replacing it.
