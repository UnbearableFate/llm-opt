# 017 run handled labels queued attempts as running

Reported by researcher-T-0050 at 2026-12-02T04:32:08+00:00. Plugin build `b299b8e665845478-21d3dae6`.

`rl run handled ATT-0370-1,ATT-0371-1 --minutes 228 --note …` printed `checked, still running` for both attempts. PBS jobs 4360560.opbs and 4360561.opbs were queued at the time. `rl show` confirmed that both execution states stayed queued and the reminder times moved. The summary can mislead readers about allocation. I used PBS and the attempt records to confirm the actual state.
