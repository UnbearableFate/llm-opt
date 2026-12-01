# 任务书：M0 本机环境、依赖锁与包骨架

上级：H-0001 / T-0001（scientist-H1）。总计划：research/work/T-0001/plan.md。背景：docs/start/H00_physics_optimizer_framework_plan.md §2、§10 M0；docs/constraints.md。
参考实现（只读，复用时在代码注释里注明来源）：/home/yu/workspace/bb-muon（其 pyproject.toml 已在 x86 与 aarch64 上锁过 torch 2.12.1+cu130 和 EO；注意它锁的 EO 是 main 快照 5e094bd，本项目必须锁 v0.5.0）。

## 要做的

1. **pyproject.toml / uv.lock**（只有本任务改它们；之后的任务不再改）
   - Python 3.13（保留 `.python-version`）。保留现有依赖（latticedb、pypdf、pyyaml）；若它们阻碍 aarch64 解析，不要删，作为 blocker 报告。
   - `torch==2.12.1`，从 `https://download.pytorch.org/whl/cu130`（explicit index）取；`[tool.uv] environments` 同时包含 linux x86_64 与 linux aarch64，使 uv.lock 含两个平台的 wheel。
   - `emerging-optimizers` 以 git 依赖锁定 `rev = "78d0548380adb01fcb62455dff0586c5b7a4a32e"`（v0.5.0）。
   - `transformers`、`datasets`、`tokenizers`、`huggingface-hub`、`numpy`、`pyarrow`、`datasketch`（代码近重复检测用）；dev 组：`pytest`、`ruff`。版本由 uv 解析后锁定即可。
   - 不引入 accelerate、deepspeed、megatron、nemo-automodel（约束禁止；若某包把 accelerate 作为传递依赖拉进来，报告而不是绕过）。
   - 构建：`[tool.uv.build-backend] module-name = "physopt"`；CLI 入口 `physopt = "physopt.cli:main"`；删除 `src/llm_opt/` 存根。
2. **muon-moe-routing**：以 git submodule 放在 `vendor/muon-moe-routing`，检出 `7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d`。不把它当作包安装；后续由适配层通过 `sys.path`/pytest `pythonpath` 引用 `vendor/muon-moe-routing/code`。在 pytest 配置里加入该路径。
3. **包骨架** `src/physopt/`：子包 `runtime/ models/ data/ optim/ methods/ services/ experiments/ configs/`，各含 `__init__.py` 与一行职责说明（见 H00 §3.1 表）。不要实现后续任务的内容。
4. **`physopt doctor`**（`src/physopt/doctor.py` + CLI 子命令 `physopt doctor --out PATH`）写 JSON：hostname、CPU 架构与核数、内存、Python、torch 版本与 `torch.version.cuda`、cuDNN、NCCL 版本（`torch.cuda.nccl.version()`）、驱动版本（nvidia-smi 查询）、每块 GPU 名称与总 HBM、`torch.distributed` 可用后端（gloo/nccl/mpi）、EO 版本与安装来源 commit（从安装元数据 `direct_url.json` 读）、vendor 子模块 HEAD、本仓库 commit 与是否 dirty、transformers/datasets/tokenizers 版本。不能取得的字段写 null 并附原因，不要猜。
5. **测试** `tests/env/`：
   - 导入：`from torch.optim import AdamW`；`from emerging_optimizers.orthogonalized_optimizers import Muon`；`from emerging_optimizers.legacy_soap import SOAP`；`from emerging_optimizers.shampoo import Shampoo, KlShampoo, KlSoapV3`（若某个名字在 v0.5.0 不存在，测试应如实失败并在交付说明里写明实际可用名字）。
   - 训练：一个两层小 MLP（含二维矩阵）在 CPU 上用 AdamW、Muon、SOAP、Shampoo 各走 3 步，loss 有限且参数改变；CUDA 可用时在 GPU 上重复（无 CUDA 时 skip，并在测试输出中可见）。
   - gloo：用 `torch.multiprocessing` 起 2 个 CPU 进程，`init_process_group("gloo")` + `all_reduce` 正确。
   - 锁文件：解析 uv.lock，断言 torch 2.12.1 同时有 x86_64 与 aarch64 的 wheel，EO 的源 commit 为 78d0548…。
   - doctor：运行并检查 JSON 含上述键。
6. 在 `research/work/T-0001/env/` 提交一份本机 doctor 输出 `doctor-l4.json`。

## 完成判据

`uv sync --frozen && uv run --frozen pytest -q tests/env` 全部通过（本机有 CUDA，GPU 测试必须实际运行而非 skip）。

## 不要做

- 不提交任何 Miyabi 作业；aarch64 只做锁解析，不声称已在 aarch64 上导入/训练。
- 不全局 monkey-patch 上游；不修改 vendor 内容。
