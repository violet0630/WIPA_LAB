# -*- coding: utf-8 -*-
"""实验参数定义与解析。可在命令行探索不同超参数对模型效果的影响。"""
import argparse


def parse_args():
    ap = argparse.ArgumentParser(description="KG Link Prediction (TransE/TransR + BPR)")
    # 数据与输出
    ap.add_argument("--data-dir", default="data/freebase", help="train/valid/test.txt 所在目录")
    ap.add_argument("--out-dir", default=None, help="结果输出目录；缺省为 data-dir 下的 run_<exp>")
    ap.add_argument("--exp", default="transe", help="实验名，用于输出目录与日志命名")
    # 模型
    ap.add_argument("--model", default="transe", choices=["transe", "transr"])
    ap.add_argument("--dim", type=int, default=100, help="嵌入维度")
    ap.add_argument("--p-norm", type=int, default=2, choices=[1, 2], help="打分函数范数 L1/L2")
    ap.add_argument("--normalize", type=int, default=1, choices=[0, 1], help="h/t 嵌入是否单位化")
    # 训练
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=0.0, help="嵌入 L2 正则系数（weight decay）")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=25, help="每隔多少轮在验证集上评估")
    ap.add_argument("--neg-mode", default="tail", choices=["tail", "head", "both"],
                    help="负采样方式：替换尾实体 / 替换头实体 / 二者各一（选做）")
    ap.add_argument("--add-reverse", action="store_true", help="添加反向三元组补充图谱结构")
    ap.add_argument("--num-workers", type=int, default=0)
    # 其他
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="cpu / cuda / auto")
    ap.add_argument("--no-case-study", action="store_true", help="跳过链接预测案例分析输出")
    return ap.parse_args()
