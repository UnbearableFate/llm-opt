# 014 Idle "work ended" sessions keep their MCP ssh channels and exhaust Miyabi's sshd MaxSessions

- Who / when: scientist-H1.2.1, 2026-12-02 ~03:10 UTC. Plugin build b299b8e665845478-21d3dae6.
- Symptom: researcher-T-0048 (execute task, design sealed) could not reach host miyabi-g: the shared ssh control master
  allows 10 sessions (sshd MaxSessions) and all 10 were held by the pi-env-mcp servers of live Claude sessions.
  `rl session list` showed 7 of those sessions idle with "its work ended" (researcher-T-0044, researcher-T-0045,
  reviewer-RV-0044/0045/0046/0051/0052).
- Trigger: every session the plugin opens (researcher, reviewer) starts the project's MCP servers, including
  pi-env-mcp, which opens one ssh session through the shared master. Finished sessions stay open while idle, so the
  channel count only grows.
- Records: T-0048 (blocked), RQ-0008 (decision request to the user), T-0045 and RV-0052 (finished, sessions still open).
- Part: session management (sessions left open after their task ended) x external MCP resource limits.
- Effect: a sealed experiment cannot start; no GPU time lost.
- Workaround: asked the user (RQ-0008) to close idle sessions or raise MaxSessions. My own `rl session close` of the
  two sessions of my tasks was refused by Claude Code's auto-mode permission check, not by rl.
- Suggestion: close a session automatically once its task is accepted/closed and it is idle (or make that a project
  option), or start remote MCP servers only for roles that need them (reviewers rarely need Miyabi).
