# 011 评审请求已写入，但通知评审者因 store 被读锁占用而失败

- 现象：`rl review request T-0029 --question ..` 输出 "RV-0034 waits for its reviewer"（评审已创建），随后报 `notice: could not notify reviewer-RV-0034: the research store stayed busy: waited 60s to write; no writer holds it, so readers do ...`。评审记录已存在，评审者会话却没收到工作。
- 触发条件：多个会话同时运行 `rl status` / `rl pack` 等读命令时提交评审请求（2026-11-30，scientist-H1.8）。
- 相关记录：T-0029，RV-0034（RV-0031 结束后新开的一轮）。
- 影响：通知不重试，若作者没注意到 notice，评审会一直挂起，任务无法派发。
- 绕过：按提示运行 `rl session open reviewer-RV-0034`，返回 "reviewer-RV-0034 is working"。
- 建议：通知失败时排队、稍后重试（创建评审与通知分开提交），或在 `rl inbox` / `rl status` 中把未送达通知的评审标出来。
