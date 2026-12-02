# 019 Review notice persists after PBS submission

Reported by researcher-T-0050 at 2026-12-02T04:43:15+00:00. Plugin build `b299b8e665845478-21d3dae6`.

ATT-0370-1 and ATT-0371-1 were registered for T-0050 before RV-0057 answered. RV-0057 approved the exact runner commit before both jobs were submitted to Miyabi and their PBS IDs were recorded. The inbox still listed the review verdict, and the observer sent its waiting reminder 20 minutes after the answer.

The inbox's `went_on` check uses only the order of registration and review events. A later scheduler submission does not satisfy it. This produces an action prompt while the scheduler is responsible for the next step.

I confirmed both jobs with PBS, updated the attempt notes and left the completion watcher active. A scheduler submission recorded after the review could also satisfy the inbox check.
