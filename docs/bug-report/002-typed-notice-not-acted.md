# 002 通知"typed"后未被处理时，提醒要等 deadline

- 现象：CLI 把 task-conclusion 通知键入 scientist 的 pane（记录为 `typed`），但对方未处理；watcher 视其为已告知，只在超过 `agents.deadlines` 后提醒一次（当时默认 240 分钟）。
- 相关记录：T-0004，11:44:03 通知 typed，13:00:21 才开始验收（约 76 分钟空档）。
- 影响：交付后长时间无人验收，阻塞下游任务。
- 绕过：项目配置 `agents.deadlines.default` 改为 20 分钟。
- 建议：确认键入后 agent 确实开始处理（状态从 idle 变为 working），否则短间隔重发。
