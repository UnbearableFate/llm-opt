# 009 任务合并后不清理 worktree

- 现象：`gitops.remove_worktree` 已定义，但没有任何调用方；`rl task accept` 合并后 `llm-opt-worktrees/T-x` 一直保留（到 2026-11-30 累计 30 个，各含 .venv，位于 NFS）。
- 触发：任何任务验收合并。
- 相关记录：T-0002…T-0023。
- 影响：磁盘与 NFS 负担；`git worktree list` 噪声。
- 另：含已初始化子模块的 worktree，`git worktree remove` 报 "working trees containing submodules cannot be moved or removed"，`submodule deinit -f` 后仍拒绝。
- 绕过：项目规则（constraints.md，用户 2026-11-30）由验收者清理；子模块 worktree 确认 `git status --porcelain` 干净后 `rm -rf` + `git worktree prune`。
- 建议：accept 合并成功后调用 remove_worktree，并处理子模块情形。
