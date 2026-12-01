# -*- coding: utf-8 -*-
"""实验二 · 任务 3 代码框架：KG_Link_Prediction_TransE

对应《实验 2》4.2 节的框架结构：
  main_kg.py              主流程：加载数据 → 训练 → 验证/测试评估 → 保存结果
  parser_kg.py            实验参数定义与解析（学习率、批大小、轮数、设备、路径等）
  loader_kg.py            【含 TODO 补全】数据读取、反向三元组、正负样本生成（负采样）
  KG_embedding_model.py   【含 TODO 补全】TransE / TransR 打分函数 + BPR 损失
  metrics_kg.py           链接预测指标：MR、MRR、Hits@K（raw 与 filtered）
  log_helper.py           日志系统
  model_helper.py         模型保存 / 加载

用法（在 LAB_02/ 目录下执行）：
  python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase
"""
