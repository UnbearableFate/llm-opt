# T-0003 · 数据流 v1 交付报告

清单：`src/physopt/configs/data/v1.json`（指纹见 `physopt data info`），数据：`/home/yu/workspace/llm-opt-data/v1`。

## 固定的来源

| 项 | revision（Hub commit） | 文件 |
| --- | --- | --- |
| HuggingFaceFW/fineweb-edu | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | `sample/10BT/000_00000.parquet`（只读到前 170,904 行即满足配额） |
| codeparrot/codeparrot-clean | `35a59fb025bc0a102f7d96eac09d145b896d487b` | `file-000000000001.json.gz`、`file-000000000002.json.gz`（200,000 条记录） |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0（仅 tokenizer 四个文件） | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | 词表 32000，unk/bos/eos = 0/1/2 |

## 实际 token 数（含每文档一个 EOS；预测位置 = 序列数 × L）

| 域 | split | 文档 | 组 | token | L=1024 序列 / 预测 token | L=2048 序列 / 预测 token |
| --- | --- | ---: | ---: | ---: | --- | --- |
| text | train | 21,381 | 21,381 | 25,003,810 | 24,417 / 25,003,008 | 12,208 / 25,001,984 |
| text | dev | 832 | 832 | 1,004,475 | 980 / 1,003,520 | 490 / 1,003,520 |
| text | test | 842 | 842 | 1,005,128 | 981 / 1,004,544 | 490 / 1,003,520 |
| text | probe | 129 | 129 | 130,649 | 127 / 130,048 | 63 / 129,024 |
| code | train | 1,730 | 822 | 5,006,554 | 4,889 / 5,006,336 | 2,444 / 5,005,312 |
| code | dev | 444 | 251 | 1,002,122 | 978 / 1,001,472 | 489 / 1,001,472 |
| code | test | 370 | 245 | 1,003,483 | 979 / 1,002,496 | 489 / 1,001,472 |

配额规则：每个 split 的 token ≥ 目标 + max(L)=2048，保证两种长度下预测 token 都 ≥ 目标（训练 ≥ 25M / 5M，开发与测试 ≥ 1M，探针 ≥ 128k）。丢弃的尾部 token 数逐 split 记录在清单 `sequences.*.tail_tokens_dropped`。

## 去重与分组统计

- 文本：扫描 170,904 篇；长度过滤 159；规范化后精确重复 43；留 170,702。
- 代码：扫描 200,000 个文件；长度过滤 1,517（<100 或 >100,000 字符）；精确重复 0（codeparrot-clean 已去重）；留 198,483。近重复判定 = 5-gram 词元 shingle 集合的**精确** Jaccard ≥ 0.85；MinHash（128 perm）+ LSH（32 带 × 4 行）只负责提出候选，每个候选都用精确 Jaccard 确认（早先版本用签名估计值判定，评审 RV-0002 F1 给出漏判反例，已改）。确认的近重复文件对 82,923 个，使 75,327 个 repository 合并为 60,048 个组（并入 15,279 个）。
- 发布前审计：对被选中的 2,544 个代码文件做完备的精确两两比较（按集合大小过滤，J ≤ min/max，故不漏），发现 37 对 J ≥ 0.85，全部已在同一组，需要新增合并 0 次；若发现不同组的合格对，会合并并重选，直到没有。
- 独立核对（一次性脚本，自带分词与集合运算，不调用 `physopt.data.dedup`）：回读被选中文件的源记录，337,172 个大小相容的文件对逐一精确计算，train/dev/test 之间 J ≥ 0.85 的文件对为 0（同 split 内 37 对），同一 repository 出现在多个 split 的次数为 0。

## 构建耗时与磁盘

- 构建（流水线本身，32 进程，含 tokenize、MinHash、精确确认与审计、写盘；源文件已缓存）：约 145 s（文本 10 s，代码 134 s）；`physopt data build` 端到端 2 min 28 s，总 CPU 约 13.6 cpu·min。冷缓存下载合计 ≈ 3.0 GB（FineWeb 一个 2.15 GB parquet，codeparrot 四个约 0.25 GB 文件，为求校验和而全部下载，实际只用前两个）；前 2.4 GB（parquet + 1 个代码文件）实测约 52 s。
- 同一清单重建：全部输出校验和逐字节相同（`physopt data build --manifest … --force`；现行语义下输出与清单不一致会报错且不替换任何东西，`--update` 才接受）。
- 磁盘：`v1/` 84 MB（72,759,157 字节，39 个文件）；源文件缓存 `hf_cache/` 3.0 GB（可删，重建时重新下载并按清单校验）。

## 需要使用者知道的

1. 文本训练集只有 25.0M token：P1 的 0.05–0.2B token/臂意味着 2–8 个 epoch 的重复曝光；需要更多时用 `physopt data build --target text.train=… --manifest <新清单> --version <新名>` 一条命令放大（FineWeb 的这一个 parquet 共 726,000 行，训练侧约可到 0.6B token；再大需在清单里加固定文件）。
2. 序列跨文档打包，不做文档间 attention mask（与 plan §2.2.5「固定 packing」一致）；样本的 `group_id` 是首 token 所在文档的组（int63 哈希），整条序列触及的全部组用 `SequenceDataset.spanned_groups(i)`。
3. 文档内的字面量 `</s>`、`<s>`、`<unk>` 按普通文本分词（丢弃内存中的 added-token 表），所以 id 0–2 不会出现在文档内部，EOS 只作文档分隔。
4. 最终测试集默认拒读（`FinalTestAccessError`），`allow_final_test=True` 才可读并记录 `final_test_access` 事件；测试与 `verify` 对其只校验存在与校验和。
5. 构建的安装语义：私有 staging 目录 + 每版本文件锁，写完才安装；版本名只能是数据根下的单个普通名字（不能是 `.`/`..`/含路径分隔符/`hf_cache` 等）；最终测试集读取的审计事件先于任何 token 文件被打开，且在没有任何记录通道成功时读取失败。
6. 未改 pyproject/uv.lock；`physopt data` 子命令挂在 `src/physopt/cli.py`（仅加 7 行，与 T-0004 的 CLI 改动可能在合并时需手工并排）。
