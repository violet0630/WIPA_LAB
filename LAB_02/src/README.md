# LAB_02 · src 代码说明

实验二（知识图谱）的全部代码与任务对照。所有脚本均在 **`LAB_02/` 目录**执行（即 `src/` 的上一级）。

## 任务 ↔ 代码 ↔ 输出对照

| 实验任务 | 代码 | 输入 | 输出 |
|---|---|---|---|
| 任务 1：电影知识图谱子图抽取（≥3000 实体、质量过滤、ID 映射） | `01_extract_subgraph.py`（scan / collect / build 三步） | `data/freebase_douban.gz`（2GB，原始 N-Triples） | `data/freebase/{sample.tsv, collect_film.tsv, stats_full.json, rel_freqs_full.json, stats.json, entity2id.txt, relation2id.txt, train.txt, valid.txt, test.txt}` |
| 任务 2：8:1:1 数据集划分 | `01_extract_subgraph.py`（build 内第 5 步） | 抽取出的子图三元组 | `data/freebase/{train,valid,test}.txt`（每行 `h r t` 空格分隔） |
| 任务 3：TransE + BPR 链接预测（负采样、模型、训练、评估） | `KG_Link_Prediction_TransE/`（完整框架，含 TODO 补全处） | `data/freebase/{train,valid,test}.txt` | `data/freebase/runs/<exp>/{train.log, checkpoint.pt, metrics.json}` |
| 报告统计 | `02_analyze_subgraph.py` | `data/freebase/{train,valid,test}.txt` | `report_data/*_analysis.json`（度分布、连通性、关系构成） |

## 代码框架（KG_Link_Prediction_TransE/）

对应实验要求 4.2 节的框架结构，其中标注【TODO】的为要求自行补全的模块（已补全）：

| 文件 | 职责 | 关键点 |
|---|---|---|
| `main_kg.py` | 主流程：加载数据 → 构建并训练模型 → 验证/测试评估 → 保存结果 | 最优检查点按验证集 MRR 挑选；附带链接预测案例分析 |
| `parser_kg.py` | 参数定义与解析（学习率、批大小、轮数、设备、路径等） | 超参数探索入口 |
| `loader_kg.py` | 【TODO 已补全】读取数据、可选反向三元组、正负样本生成 | 负采样：正样本随机替换尾实体，排除 (h,r) 真实尾实体集合；【选做】支持替换头实体（head）与头尾混合（both） |
| `KG_embedding_model.py` | 【TODO 已补全】实体/关系向量化、TransE / TransR 打分、BPR 损失 | 打分统一为“越大越真实”：`score = -‖h+r−t‖_p`；BPR：`-Σ log σ(f_pos − f_neg)` |
| `metrics_kg.py` | 链接预测指标 MR / MRR / Hits@1/3/10 | raw 与 filtered（过滤式）两种设定 |
| `log_helper.py` | 日志系统（控制台 + 文件） | |
| `model_helper.py` | 模型保存 / 加载（检查点） | |

## 复现命令

```bash
cd LAB_02

# 任务 1：子图抽取（三步，前两步各需全量流式扫描一次）
python src/01_extract_subgraph.py --step scan     # 全文件统计 + 蓄水池抽样
python src/01_extract_subgraph.py --step collect  # 流式切出 film.* 电影领域三元组
python src/01_extract_subgraph.py --step build --target-entities 10000 --out data/freebase

# 任务 2 在 build 内完成（8:1:1 + 训练集覆盖校验）；子图统计：
python src/02_analyze_subgraph.py --data-dir data/freebase --out report_data/freebase_analysis.json

# 密度对比（选做）：复用 collect 原料，放宽目标规模得到 loose 子图
python src/01_extract_subgraph.py --step build --target-entities 25000 --out data/freebase_loose

# 任务 3：TransE + BPR（默认 tail 负采样）训练与测试评估
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_dim100

# 其他实验配置示例（详见实验报告第 6 节）
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_dim200 --dim 200
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_head --neg-mode head
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_both --neg-mode both
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_rev --add-reverse
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transr_dim100 --model transr
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_l2 --l2 0.0001
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase_loose --exp loose_dim100
```

每次训练输出目录为 `--data-dir` 下的 `runs/<exp>/`，包含 `train.log`（训练过程）、`checkpoint.pt`（最优模型）、`metrics.json`（完整指标与案例分析）。实验报告中的全部结果均由上述命令复现，关键指标同时备份在 `report_data/`。

## 关键实现说明

1. **子图抽取**：对 2GB 压缩文件做单遍流式扫描（全程不落盘解压，内存约 1GB）。第一步按关系前缀切出 `film.*` 电影领域全部 3,546,649 条三元组（912,081 实体 / 127 关系）；第二步按实验说明的统计过滤思想做两层过滤——关系频次 ≥20、实体度数 ≥d 并**迭代执行至不动点（d-核）**，d 由脚本按目标实体数自动搜索（本实验 dense 子图 d=25：9,889 实体 / 52 关系 / 244,138 三元组 / 平均度 49.4）。实体/关系按字典序映射为从 0 开始的连续编号。
2. **数据集划分**：shuffle（seed=42）后按 8:1:1 划分；并做训练集覆盖校验——valid/test 中出现而 train 未见的实体，其三元组移入 train（本数据集移动数为 0，train 天然覆盖全部实体与关系）。
3. **负采样（实验要求）**：均匀采样 t⁻ ≠ t 且 (h, r, t⁻) 不在训练集真实尾实体集合中（拒绝采样实现，命中真实尾实体时重采），确保负样本语义上必为错误。【选做】head 模式替换头实体并排除训练集真实三元组，both 模式头尾各一个。
4. **BPR 损失**：`L = -Σ log σ(score_pos - score_neg)`，其中 `score = -‖h+r−t‖_2`（越大越真实），与实验说明“正样本得分提升、负样本得分压低”的优化目标一致。
5. **评估**：测试集上对每个 (h, r, t) 将真实尾实体 t 与全部实体按得分排序；过滤式设定剔除 (h,r) 的全部已知真实尾实体。报告 MR、MRR、Hits@1/3/10（raw 与 filtered 两种）。训练中按验证集过滤式 MRR 保存最优检查点，测试评估加载最优检查点。
