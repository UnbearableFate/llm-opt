# 018 Task check prints None as the commit count

Reported by researcher-T-0050 at 2026-12-02T04:32:08+00:00. Plugin build `b299b8e665845478-21d3dae6`.

`rl task check T-0050` printed `None commit(s) after design f964cdaf5` while task branch sr/T-0050 was at 1b8b8a806428, one commit past the sealed design. The same summary appeared in the task's inbox expansion. The display obscures whether the task advanced. I checked `git log f964cda..HEAD` in the task worktree and used RV-0057 to confirm the exact commit was reviewed.
