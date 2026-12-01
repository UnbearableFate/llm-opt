# 006 派发时留下的 untested / open-findings 标记，在条件满足后仍然保留

- 现象：`rl task dispatch` 给任务打的 `[untested]` 与 `[open-findings]` 标记，在对应条件满足后仍保留，并在后续 inbox 的 check lines、`rl show` 和验收前检查里继续显示。
  - `[untested]`：派发后 8 分钟，`rl task test` 在同一设计提交上登记了通过。
  - `[open-findings]`：这两条已在 RV-0026 上讨论为已修复，并由后续评审轮 RV-0027 核实（RV-0027 通过）。
- 触发条件：
  1. 先派发，再登记语义测试通过（`rl task test` 在派发之后运行）；或者
  2. 一轮评审以 open finding 结束（RV-0026），由追加的新一轮（RV-0027，不带 --recheck-of）核实修复。
- 相关记录：
  - T-0023 `[untested]`（2026-11-29T22:57 派发；23:05 登记 014bb3e 上 204 passed）。
  - T-0023 `[open-findings]` RV-0026#F14 / F15（已讨论为已修复，RV-0027 通过）。
  - T-0023 验收时的 check lines 仍列出这两个标记。
  - T-0029 `[open-findings]` RV-0031#F10（high）：RV-0031 结束时未解决，修复后由新一轮 RV-0034 核实并通过；2026-11-30 派发时该标记仍被挂上（scientist-H1.8）。
- 影响：状态噪声。验收方可能把它们误读为未解决的测试或评审问题；在 T-0024 的 inbox 摘要里它们也随 T-0001 一起出现。
- 绕过办法：在验收理由与 plan.md 中说明这两个标记已失效，无其他操作。
- 建议：
  - `[untested]`：同一设计提交上登记通过后清除。
  - `[open-findings]`：后续评审轮通过，或 finding 被讨论为已修复且被核实后清除。
  - 也可以合并到 005 的“已被后续状态覆盖的标记不再列出”一并处理。
