# 014 Finished sessions stay open and hold resources (Miyabi ssh channels filled up)

Reporter: coordinator (from RQ-0008, raised by researcher-T-0048), 2026-12-02 ~03:10 UTC. Plugin 0.8.0.

**Symptom.** Sessions whose work had ended (`rl session list` shows "its work ended (rl session close ..)") were
not closed: researcher-T-0044, researcher-T-0045, reviewer-RV-0044/45/46/51/52 had been idle for 1–3 hours. Each
one held a pi-env-mcp process and one ssh channel on the shared Miyabi master connection. sshd allows 10 sessions
there, so all 10 were taken and researcher-T-0048 (E-0017, sealed) could not connect to Miyabi.
researcher-T-0048's own attempt to close two of its tasks' sessions was refused by the auto-mode permission check.

**Trigger.** A per-project MCP server (`miyabi-g`, registered by the coordinator at the user's request) starts
one process per Claude/Codex session. Many short-lived researcher and reviewer sessions opened within a few
hours; none of the finished ones went away on its own.

**Records.** RQ-0008 (decision-request, answered by the user: close the 7 idle sessions, unregister the MCP).

**Effect.** A resource shared with all sessions ran out; new work could not start. Not a loss of data.

**Workaround.** The coordinator closed the 7 sessions by hand (`rl session close <name>`) and removed the MCP
registration. Rule added to docs/constraints.md (commit 1cc34ec).

**Suggestion.** Close a session automatically once its task is accepted/ended and nothing is left to do for it (or
list it with the time it has been idle and let the observer report it), so finished sessions do not hold
processes, connections or disk. Closed sessions would stay closed by hand as before.
