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

## Addendum (2026-12-02, coordinator): why finished sessions stay open

Read from plugin source (sessions.py `close_for_task`, `ending_task`; cli.py `handoff`):
- A session is closed only inside the command that ends its work (e.g. `rl task accept`), and only if it is idle
  at that moment. If it is still working then (e.g. a researcher writing its last note after delivery), it stays
  open and nothing retries: the observer (`rl watch`) does not close sessions (AGENTS.md principle 3).
  Likely case here: researcher-T-0049 (T-0049 accepted, session still open ~1.5 h later). I found no record that
  its closing was skipped, so this is an inference.
- Reviewers close with their task's end, not when their review passes. A reviewer whose review passed stays open
  until its task is accepted, which can be days. At 04:50 UTC seven passed reviewers (RV-0054..0060) were idle.
  Total open sessions that hour: 19, of which 8 had nothing left to do.

**Suggestion (adds to the one above).** (a) Retry: when a session's work has ended and it is idle, close it the
next time any command runs `handoff`, or let the observer only *report* it (it must not close, by principle 3) so
the coordinator can close it. (b) Close a reviewer once its review has passed (or its round is closed) and no
follow-up is open, instead of at the task's end.
