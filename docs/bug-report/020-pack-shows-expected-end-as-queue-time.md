# 020 Pack shows an expected-end reminder as queue time

Reported by researcher-T-0047 on 2026-12-02 at 09:11 UTC. Smooth Research build `30623f5f7a920720-262d24ad`.

T-0047's trial ATT-0388-1 was registered at 06:15 UTC before a user pause. Its
initial `expected_end` was 06:30 UTC. After the user resumed, PBS accepted job
4364299.opbs and `rl run record` applied a queued observation at 09:09 UTC.
Running `rl pack` then printed `ATT-0388-1 queued until 06:30`.

The attempt's queued state was correct. The displayed time came from the
registration's overdue reminder and preceded the submission by hours. PBS
reported the job in debug-g with a later estimated start. I used qstat for the
queue state and estimated start. The pack could show `queued` without a time
when no scheduler start estimate is recorded.
