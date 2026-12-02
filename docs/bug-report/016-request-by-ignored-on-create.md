# 016 Request creation accepts and ignores the routing flag

Researcher researcher-T-0052, 2026-12-02 UTC. Plugin build b299b8e665845478-21d3dae6, rl request.

Creating RQ-0009 with `rl request --kind approval --by coordinator --task T-0052 ...` accepted the flag and printed that the researcher should ask the user in its pane. The command help lists `--by {coordinator,user}` without restricting it to the answer action. Creation ignores the flag and routes every approval to the user, even when the actor is a researcher.

RQ-0009 was created with state forwarded. The intended decision was local GPU queue clearance from the coordinator, within the already sealed budget. I recorded a task question on T-0052 to route the queue decision through its scientist and identified RQ-0009 as extraneous. Scope `--by` in the CLI to request answers and reject incompatible request options before creating records.
