# 004 watcher 用插件缓存副本，且常驻不重载；`rl watch start` 无法替换存活的 watcher

- 现象：各 session 经 `SMOOTH_RESEARCH_RL` 使用 dist 构建（/home/yu/workspace/smooth-research/dist/...），而 watcher 由已安装插件启动，运行 ~/.claude/plugins/cache/smooth-research/smooth-research/0.5.0 的代码；它是常驻进程，模块只在启动时导入，重新编译后仍跑旧逻辑。`rl watch start` 在心跳新鲜时只返回 "the observer runs"，没有重启选项。
- 相关记录：旧 watcher pid 1979465（2026-11-29 08:35 起），2026-11-29 17:06 手动替换为 pid 2886434。
- 影响：插件改动（如 reviews_per_round）对 watcher 不生效，两边可能按不同规则工作。
- 绕过：kill 旧进程，在其 herdr pane 中用 dist 路径执行 `SMOOTH_RESEARCH_RL=<dist rl> <dist rl> watch run`。
- 建议：`rl watch restart`；watcher 检测到代码 build-id 变化时自行退出/重启；status 显示 watcher 的代码来源。
