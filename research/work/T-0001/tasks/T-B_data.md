# 任务书：固定 token 数据流（v1）

上级：H-0001 / T-0001（scientist-H1）。总计划：research/work/T-0001/plan.md（§4 是与运行时核心共享的数据接口，必须照做）。
规范来源：docs/plan.md §2.2、docs/constraints.md「数据」、docs/start/H00 §4.2。依赖：T-A 已合入（环境与包骨架）。
只改：`src/physopt/data/`、`src/physopt/configs/data/`、`tests/data/`、CLI 中 `physopt data …` 子命令。不改 pyproject/uv.lock（需要新依赖时报告 blocker）。

## 数据与切分

- 文本域 A（domain_id=0）：HuggingFaceFW/fineweb-edu，`sample/10BT` 子集的固定 parquet 文件。代码域 B（domain_id=1）：codeparrot/codeparrot-clean 的固定文件。构建时用 `huggingface_hub` 取得当时的 commit SHA，写入清单并在之后只按该 SHA 下载；文件列表固定。
- tokenizer：只下载 TinyLlama/TinyLlama-1.1B-Chat-v1.0 的 tokenizer 文件（tokenizer.json、tokenizer.model、tokenizer_config.json、special_tokens_map.json），锁定 revision SHA；不加载权重，不套聊天模板。断言词表 32000，记录 BOS/EOS id。
- 文本：规范化（Unicode NFC、去首尾空白）后按内容 SHA256 精确去重；group_id = 该哈希。代码：group_id = repository（`repo_name`）；跨 repository 的精确重复文件只保留首个（按固定顺序）；近重复用 MinHash（datasketch，128 perm，5-gram token shingle，Jaccard ≥ 0.85）把相关 repository 用并查集并入同一组。过滤规则（长度下限等）写进清单。
- 切分：`int(SHA256((group_id + "|split-v1").encode()).hexdigest(), 16) % 10000`：0–49 开发、50–99 最终测试、其余训练。先分组切分，再打包。
- 最终测试集：构建并写校验和，但运行时 API 默认拒绝读取（需要显式 `allow_final_test=True`，并在事件中记录）；本任务的测试不得读取其 token 内容（只核对文件存在与校验和）。
- 机制探针集：从训练组中按固定种子另划出不与开发/测试重叠的 128k token（文本），单独文件。

## v1 构建规模（参数化，可一条命令扩大）

- 文本：训练 ≥ 25M 有效 token；开发 1M；最终测试 1M；探针 128k。
- 代码：训练 ≥ 5M；开发 1M；最终测试 1M。
- 写到 `$PHYSOPT_DATA_ROOT`（默认 `/home/yu/workspace/llm-opt-data`）下 `v1/`，不进 git。清单 `src/physopt/configs/data/v1.json`（进 git）：源 repo/revision/文件名/文件字节数与校验和、tokenizer revision 与文件校验和、过滤与去重规则、近重复参数、切分盐、种子、每个 split×domain 的文档数/组数/token 数、输出文件校验和。

## 存储与读取

- 每个 split×domain：文档按切分后固定顺序（种子打乱）连接，文档之间插入 EOS，存为 uint16 扁平数组（`.npy`，memmap 读取）+ 文档边界与 group_id 索引。
- 定长序列：长度 L（P1 用 1024）。第 i 条序列 = tokens[i·L : i·L+L+1]，`input_ids = w[:-1]`，`targets = w[1:]`（causal shift 只做这一次），`loss_mask` 全 1（最后不足一条的尾部丢弃并在清单中记录数量）。`sample_id` = (split, domain, L, i) 的稳定整数编码。
- `SequenceSource`（plan.md §4）：给定 seed、全局 batch 序列数 G，第 t 步全局 batch = 该 epoch 的种子置换 `perm[(t·G) : (t+1)·G]`（numpy PCG64，种子由 (seed, epoch) 派生），跨 epoch 时继续下一个置换。rank r、microbatch j 取全局 batch 内固定切片；全局 batch 的样本集合与 W、microbatch 数无关。`state_dict()` 保存 (epoch, position, seed, 数据清单指纹)，`load_state_dict()` 后下一批样本 ID 与不中断时一致。无多 worker、无有状态 collator。
- 双域：提供按域配额的组合源（例：A/B 各半），每域独立游标；首版只要求能构造并恢复，比例固定。
- 评估读取：开发集按固定顺序取前 K 条（不打乱）。

## 测试 `tests/data/`

切分哈希与公式一致（手算样例）；同组文档不跨 split；代码近重复被并组（构造样例）；序列 shift 正确；`SequenceSource` 在 W=1/2/4、microbatch 1/2/4 下全局 batch 样本集合相同；中途 state_dict/load 后下一批 ID 一致；跨 epoch 边界恢复一致；最终测试默认拒读；`physopt data verify` 校验清单中全部文件校验和。

## 完成判据

`uv run --frozen pytest -q tests/data && uv run --frozen physopt data verify --manifest src/physopt/configs/data/v1.json` 通过；交付说明写明实际 token 数、构建耗时、磁盘占用。
