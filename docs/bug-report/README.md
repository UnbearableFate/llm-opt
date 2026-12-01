# smooth-research 插件问题记录

规则见 docs/constraints.md（插件问题记录，用户 2026-11-30）。每个问题一个文件 `NNN-<slug>.md`，编号顺延。
模板：现象 / 触发条件 / 相关记录 / 影响 / 绕过办法 / 建议（可选）。

| # | 标题 | 发现者 | 日期 |
|---|---|---|---|
| 001 | 验收临时 checkout 不初始化 git 子模块 | coordinator | 2026-11-30 |
| 002 | 通知"typed"后未被处理时，提醒要等 deadline | coordinator | 2026-11-29 |
| 003 | `accepted by <holder>` 显示的是持有人而非验收人 | coordinator | 2026-11-29 |
| 004 | watcher 用插件缓存副本，且常驻不重载；`rl watch start` 无法替换存活的 watcher | coordinator | 2026-11-29 |
| 005 | 已修复任务的旧 done-check 标记仍列在 "not done by the process" | coordinator | 2026-11-29 |
| 006 | 派发时的 untested / open-findings 标记在条件满足后不清除 | scientist-H1 | 2026-11-30 |
| 007 | 派发前只要求语义测试通过，不检查实验自己的测试臂（如 cpu_contracts）能否通过 | scientist-H1 | 2026-11-30 |
| 008 | `rl task test` 在活动工作区里运行，并发编辑会把失败登记到无辜的提交上 | scientist-H1 | 2026-11-30 |
| 009 | 任务合并后不清理 worktree（含子模块时 git 拒绝删除） | coordinator | 2026-11-30 |
| 010 | 验收临时 checkout（sr-accept-*）残留 | coordinator | 2026-11-30 |
| 011 | 评审请求已写入，但通知评审者因 store 读锁占用而失败（不重试） | scientist-H1.8 | 2026-11-30 |
| 012 | 顺序臂循环中排队的 attempt 被判 overdue，`rl run handled` 与重复 queued 记录清不掉提醒，Stop 钩子反复拦截 | researcher-T-0024 | 2026-11-30 |
