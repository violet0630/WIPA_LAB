# Web 信息处理与应用 · 实验二：知识图谱

基于 **Freebase 电影领域大规模知识图谱**（`freebase_douban.gz`，压缩 2 GB，流式解压约 3.96 亿三元组），完成从**子图抽取 → 数据划分 → TransE 嵌入学习 → 链接预测评估**的完整流程：先流式切出 film.* 电影领域子图原料，按关系频次与迭代实体度数过滤得到稠密子图（9,889 实体，≥3000 要求）并做 ID 映射与 8:1:1 划分，再以 TransE + BPR（尾实体替换负采样）训练知识图谱嵌入模型，在测试集上评估 MR / MRR / Hits@K（过滤式 MRR 0.1534），并探索嵌入维度、负采样方式、反向三元组、TransR 模型、L2 正则与子图规模的影响。本仓库用于复现实验，只包含代码与复现说明；实验输出与报告在本地生成，不入库。

## LAB_02 目录结构

```
LAB_02/
├── data/                       数据集与抽取产物（本地生成，不入库）
│   ├── freebase_douban.gz      原始 Freebase 图谱（2 GB，勿解压，脚本流式读取）
│   └── freebase/               抽取出的电影子图：sample.tsv、collect_film.tsv、
│                               stats*.json、entity2id.txt、relation2id.txt、
│                               train.txt / valid.txt / test.txt、runs/<exp>/
├── src/                        全部实验代码（任务↔代码↔输出对照见 src/README.md）
├── output/                     实验输出汇总（本地生成，不入库）
├── report/                     实验报告 tex/pdf（本地生成，不入库）
├── report_data/                报告引用的数据文件副本（本地生成，不入库）
├── requirements.txt            Python 依赖
└── 实验2.pdf                   实验要求原文
```

## 环境配置

- Python ≥ 3.10，PyTorch ≥ 2.0；GPU（CUDA）可大幅加速训练与评估，CPU 亦可复现
- 原始数据 `data/freebase_douban.gz` 共约 3.96 亿三元组，脚本全程流式读取，**无需解压**，抽取过程仅需约 1 GB 内存与 1 GB 磁盘

```bash
cd LAB_02
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows；Linux/macOS 用 .venv/bin/pip
```

## 复现命令

所有脚本均在 **`LAB_02/` 目录**执行，按下列顺序运行即为完整实验流程：

```bash
# 任务 1：子图抽取（三步；前两步各需全量流式扫描一次，约 1 小时 + 30 分钟）
python src/01_extract_subgraph.py --step scan     # 全文件统计 + 蓄水池抽样 → data/freebase/
python src/01_extract_subgraph.py --step collect  # 流式切出 film.* 电影领域三元组 → data/freebase/collect_film.tsv

# 任务 2：质量过滤 + ID 映射 + 8:1:1 划分（build 可反复执行、调整目标规模）
python src/01_extract_subgraph.py --step build --target-entities 10000 --out data/freebase
python src/02_analyze_subgraph.py --data-dir data/freebase --out report_data/freebase_analysis.json
#   密度对比（选做）：更宽松的阈值 → 更大规模的 loose 子图
python src/01_extract_subgraph.py --step build --target-entities 25000 --out data/freebase_loose

# 任务 3：TransE + BPR 链接预测（尾实体替换负采样，150 轮，GPU 约 8 分钟）
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_dim100

# 实验报告中的对照实验（详见 src/README.md 与报告第 6 节）
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_dim200 --dim 200
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_head --neg-mode head
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_both --neg-mode both
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_rev --add-reverse
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transr_dim100 --model transr
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase --exp transe_l2 --l2 0.0001
python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase_loose --exp loose_dim100
```

每次训练输出目录为 `--data-dir` 下的 `runs/<exp>/`，包含 `train.log`（训练过程）、`checkpoint.pt`（最优模型）与 `metrics.json`（完整指标）。

## 说明

- `data/`、`output/`、`report/` 与 `report_data/` 均按仓库根目录 `.gitignore` 的 `LAB_*` 规则排除，仅存本地；仓库中的代码 + 自行下载的数据集即可完整复现全部结果。
- 实验报告引用数据的副本见 `report_data/`（本地）。
