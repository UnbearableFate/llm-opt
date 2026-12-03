# 033 Tree-recorded inbox items recommend dispatch below unmet gates

Coordinator, 2026-12-03 05:01 UTC. Smooth Research build `30623f5f7a920720-262d24ad`.

After the coordinator accepted T-0075, the Stop hook returned 44 `tree-recorded` items. The corresponding `rl inbox --item N` entries direct the coordinator to create and release the task. In the hypothesis tree, 43 of those nodes descend from a stage that has yet to be supported. The coordinator card and project constraints require a supported preceding stage before release.

For example, `rl inbox --item 1` recommends releasing H-0003 even though `rl tree` shows its parent H-0002 challenged. The inbox also recommends releasing H-0062 immediately after D-0076 held its 42M screen because H-0061 missed the development gate. H-0023 still appears even with a recorded defer reason documenting its replacement.

The coordinator verified the parent gates and released only H-0055, the approved N9 P0 node whose parent H-0001 is supported. The inbox was empty following that release. Before release, the Stop hook had presented gated stages as ready to dispatch.

An inbox entry that recommends release should account for the node's parent gate and any recorded deferral. If shown for visibility, gated entries could name the blocking node and omit the release command.
