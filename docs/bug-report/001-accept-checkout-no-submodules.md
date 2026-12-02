# 001 验收临时 checkout 不初始化 git 子模块

- 现象：`rl task accept` 在临时 checkout（`sr-accept-*`）上跑合并测试时，没有 `vendor/muon-moe-routing` 子模块，`tests/e2` 在收集阶段报错，合并被拒（merge_state: conflict）。
- 触发：任务的 done check 依赖子模块中的代码（本项目 vendor/muon-moe-routing @7c5c66a）。
- 相关记录：T-0023（2026-11-30T01:28 merge_conflict，merge commit dfa4a047fca2）。
- 影响：正常交付被误判为合并失败；科学家只能用 `rl task accept --force`，该命令又被 Claude Code 权限分类器拦截，需用户批准。
- 绕过：用户批准后 `--force` 验收；在带子模块的工作树里另行跑通 tests/e2（204 passed）并记录。
- 建议：验收 checkout 执行 `git submodule update --init --recursive`（或按配置开关）。
