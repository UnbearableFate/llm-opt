# 010 验收临时 checkout（sr-accept-*）残留

- 现象：`temp_checkout` 在 finally 中删除 `sr-accept-*`，但仍有 3 个残留：sr-accept-dzqvq4t_（11-29 14:17，T-0006 提交）、sr-accept-85a7zava（15:12，T-0005）、sr-accept-dnhrit87（19:36，T-0008）。推测验收进程被中断（超时/会话结束）时 finally 未执行。
- 影响：残留的 detached worktree 与目录。
- 绕过：确认无进行中的验收（无 merge_state: merging）后删除并 `git worktree prune`（2026-11-30）。
- 建议：rl 启动验收前清理超过一定时间、无对应 merge_proc 的 sr-accept-* 目录。
