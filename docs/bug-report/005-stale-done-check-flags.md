# 005 已修复任务的旧 done-check 标记仍列在 "not done by the process"

- 现象：首次交付 done check 失败留下的标记，在修复、重新交付并验收合并后仍出现在 `rl status` 的 "not done by the process" 中。
- 相关记录：T-0002（2026-11-29T10:20，依赖安装输出被当作失败）、T-0006（14:09，38 failed；14:31 已验收合并）。
- 影响：状态噪声，容易被误读为未解决问题。
- 建议：任务验收后，已被后续通过的 done check 覆盖的标记标为已解决或不再列出。
