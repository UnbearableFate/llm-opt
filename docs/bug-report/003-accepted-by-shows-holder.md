# 003 `accepted by <holder>` 显示的是持有人而非验收人

- 现象：`rl show T-x` / `rl task check` 的状态行写 `T-0004 accepted by researcher-T-0004`，而实际执行验收与合并的是 scientist-H1（事件日志 task.accepted 由 scientist-H1 记录）。
- 相关记录：T-0004、T-0023 等所有 prep/execute 任务。
- 影响：用户误以为研究者自行合并。
- 建议：状态行显示验收人（事件 actor），持有人另列。
