# -*- coding: utf-8 -*-
"""
汇总全部训练配置的测试集指标，生成：
  1) report_data/sweep_summary.json —— 各配置完整指标（报告引用）
  2) report/sweep_table.tex         —— 对照实验汇总表（LaTeX）
  3) report/density_table.tex       —— 子图稠密度对比表（LaTeX）

用法（在 LAB_02/ 目录下执行）：
  python src/03_collect_sweep_results.py
"""
import json
import os

RUNS = [
    # (exp, data_dir, 描述)
    ("transe_dim100", "data/freebase", "TransE $d{=}100$ + tail（基础）"),
    ("transe_dim200", "data/freebase", "TransE $d{=}200$"),
    ("transe_dim300", "data/freebase", "TransE $d{=}300$"),
    ("transe_head", "data/freebase", "负采样：替换头实体 head"),
    ("transe_both", "data/freebase", "负采样：头尾各一个 both"),
    ("transe_rev", "data/freebase", "添加反向三元组"),
    ("transr_dim100", "data/freebase", "TransR $d{=}100$"),
    ("transe_l2", "data/freebase", "TransE $d{=}100$ + L2 正则"),
    ("loose_dim100", "data/freebase_loose", "loose 子图（25,627 实体）+ 基础配置"),
]


def load_run(exp, data_dir):
    p = os.path.join(data_dir, "runs", exp, "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    rows = []
    for exp, data_dir, desc in RUNS:
        m = load_run(exp, data_dir)
        if m is None:
            print(f"[skip] {exp} 尚未完成")
            continue
        tf, tr = m["test_filtered"], m["test_raw"]
        rows.append({
            "exp": exp, "desc": desc, "data_dir": data_dir,
            "best_epoch": m["best_epoch"], "best_valid_mrr": round(m["best_valid_mrr"], 4),
            "filtered": {"MR": round(tf["MR"], 1), "MRR": round(tf["MRR"], 4),
                         "Hits@1": round(tf["Hits@1"], 4), "Hits@3": round(tf["Hits@3"], 4),
                         "Hits@10": round(tf["Hits@10"], 4)},
            "raw": {"MR": round(tr["MR"], 1), "MRR": round(tr["MRR"], 4),
                    "Hits@1": round(tr["Hits@1"], 4), "Hits@3": round(tr["Hits@3"], 4),
                    "Hits@10": round(tr["Hits@10"], 4)},
        })
    os.makedirs("report_data", exist_ok=True)
    with open("report_data/sweep_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # LaTeX 对照表
    lines = [r"\begin{table}[H]", r"\centering\small",
             r"\caption{对照实验测试集结果（过滤式；最优检查点按验证集 MRR 选择）}",
             r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
             r"配置 & 最优轮 & MR & MRR & Hits@1 & Hits@3 & Hits@10 \\ \midrule"]
    for r_ in rows:
        f_ = r_["filtered"]
        lines.append(f"{r_['desc']} & {r_['best_epoch']} & {f_['MR']:.0f} & "
                     f"{f_['MRR']:.4f} & {f_['Hits@1']:.4f} & {f_['Hits@3']:.4f} & {f_['Hits@10']:.4f} \\\\")
    lines += [r"\bottomrule\end{tabular}",
              r"\tablesource{data/freebase/runs/<exp>/metrics.json 与 data/freebase\_loose/runs/<exp>/metrics.json}",
              r"\label{tab:sweep}", r"\end{table}"]
    with open("report/sweep_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[ok] {len(rows)} 个配置 -> report/sweep_table.tex + report_data/sweep_summary.json")


if __name__ == "__main__":
    main()
