# 012 顺序臂循环中排队的 attempt 被判 overdue，`rl run handled` 与重复 queued 记录都清不掉提醒，Stop 钩子反复拦截

- 现象：一次性登记了 E-0009@2 的 13 个臂（`rl run register --minutes N`），再用一个顺序循环依次运行。排在后面的 attempt 还没轮到启动，从登记时起算的预计结束时间已过，于是 `rl inbox` 不断出现 `job-overdue ATT-x: check it with the executor and record what you find`。我把它们记为 `queued`（附说明），又运行 `rl run handled --note .. ATT-x,ATT-y,..`，提醒仍在 inbox 中，隔一阵又重新出现，Stop 钩子每次都以 "handle these, then end your turn" 拦住结束回合。03:43 到 04:35 UTC 之间约 14 次，每次只能重复同样的确认。
- 触发条件：一个任务里一次登记多个 attempt，而它们是串行执行的（BRIEF 里的 `for arm in ...; do run-arm; done`）。预计结束时间是 `rl run register` 的登记时刻加 `--minutes`，不是该臂真正开始的时刻。第 1 个臂（`cpu_contracts`，预计 30 分钟，实际 44 分钟，主机负载约 23）跑完前，其余 12 个 attempt 的预计结束都已过。
- 相关记录：T-0024，RUN-0301 到 RUN-0322（attempt ATT-0301-1 到 ATT-0322-1），2026-11-30 03:40 到 05:44 UTC。另外，`rl run handled` 的用法行 `rl run handled [-h] --note NOTE attempts` 没写明 `attempts` 只接受一个参数：多个 attempt 要用逗号分隔，空格分隔会报 `unrecognized arguments`。
- 影响：
  1. 排队中、并没有出问题的 attempt 被当成"可能丢失的作业"，要研究员反复核对。
  2. `rl run handled` 与新的 `queued` 观察都不能让该 inbox 条目消失，它过一会儿又被重发。
  3. Stop 钩子把这些条目当作必须处理的事项，反复拦住结束回合，多消耗了许多回合。
  4. 负载高时（load average 约 23）连续 12 次 `rl run record` 超过 120 秒，被移到后台。
  5. 同一时期（05:07 UTC）一次 `rl run record --state ended`（ATT-0321-1）因 `error[LOCKED]: the research store stayed busy: waited 60s to write` 失败且不重试（与 011 同类）。包装脚本没有检查返回值，该 attempt 一直停在 running，直到 `rl run import-result` 提示 "attempt is still running" 才发现，之后用 `--observed-at` 手工补记。
- 绕过办法：每次核对循环仍在运行（`pgrep`、进度日志）后，用 `rl run handled --note "..." ATT-x,...` 确认，然后结束回合；到各臂真正启动时记 `running`。本次没有改循环，因为它已经在跑。事后的办法是只在某个臂即将启动时才登记它的 attempt（`--minutes` 才准确）。
- 建议：
  - `queued` 状态的 attempt 不按"预计结束"判 overdue，或让预计结束从转入 `running` 时才开始计时；
  - `rl run handled` 应让该条目在状态改变前（或一段时间内）不再出现，Stop 钩子不应拦截已确认过的条目；
  - 一次登记多个串行 attempt 时，允许给出"预计开始时间"或登记顺序，用来推算预计结束；
  - `rl run handled --help` 写明 `attempts` 是逗号分隔的列表。
