# Probe answers benefit from a separate editorial pass

A successful tool-using probe used to print its first synthesis immediately. `ToolAgentSession` now retains the terminal assistant output in its bounded transcript, and probe mode makes one optional tool-free review exchange that can correct unsupported claims, omissions, and formatting. The pass is best-effort: expired deadlines, exceptions, empty output, or attempted tool calls preserve the completed candidate. Emergency post-budget synthesis is not reviewed, keeping worst-case timing inside orchestrator headroom.
