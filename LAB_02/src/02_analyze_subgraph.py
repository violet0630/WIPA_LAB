# -*- coding: utf-8 -*-
"""
子图分析：度分布、最大弱连通分量、关系构成、划分覆盖统计。
输出 analysis.json，供实验报告引用。

用法（在 LAB_02/ 目录下执行）：
  python src/02_analyze_subgraph.py --data-dir data/freebase --out report_data/freebase_analysis.json
"""
import argparse
import json
import os
from collections import Counter


def load_triples(path):
    triples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            h, r, t = (int(x) for x in line.split())
            triples.append((h, r, t))
    return triples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/freebase")
    ap.add_argument("--out", default="report_data/freebase_analysis.json")
    args = ap.parse_args()

    stats = json.load(open(os.path.join(args.data_dir, "stats.json"), encoding="utf-8"))
    rel_names = {}
    with open(os.path.join(args.data_dir, "relation2id.txt"), encoding="utf-8") as f:
        for line in f:
            i, name = line.strip().split("\t")
            rel_names[int(i)] = name

    triples = {}
    for name in ("train", "valid", "test"):
        triples[name] = load_triples(os.path.join(args.data_dir, f"{name}.txt"))
    all_triples = triples["train"] + triples["valid"] + triples["test"]

    # 度数分布（整个子图）
    deg = Counter()
    for h, r, t in all_triples:
        deg[h] += 1
        deg[t] += 1
    degs = sorted(deg.values(), reverse=True)
    n = len(degs)
    pct = lambda q: degs[int(n * q)] if n else 0
    deg_dist = {"min": degs[-1] if n else 0, "max": degs[0] if n else 0,
                "mean": sum(degs) / n if n else 0,
                "median": pct(0.5), "p90": pct(0.9), "p99": pct(0.99)}

    # 关系构成
    rel_counts = Counter(r for _, r, _ in all_triples)
    rel_freq = [(rel_names.get(r, str(r)), c) for r, c in rel_counts.most_common()]

    # 最大弱连通分量（union-find）
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for h, r, t in all_triples:
        union(h, t)
    comp = Counter(find(e) for e in parent)
    sizes = sorted(comp.values(), reverse=True)

    # 各划分的实体/关系覆盖
    def cover(ts):
        ents, rels = set(), set()
        for h, r, t in ts:
            ents.add(h)
            ents.add(t)
            rels.add(r)
        return len(ents), len(rels)

    split_info = {name: {"triples": len(triples[name]), "entities": cover(triples[name])[0],
                         "relations": cover(triples[name])[1]} for name in triples}

    out = {
        "stats": stats,
        "degree_distribution": deg_dist,
        "top_relations": rel_freq[:15],
        "num_relations_with_count_ge": {k: sum(1 for _, c in rel_counts.items() if c >= k)
                                        for k in (1, 5, 10, 50, 100)},
        "weak_components": {"num": len(sizes), "largest": sizes[0] if sizes else 0,
                            "largest_frac": sizes[0] / n if sizes and n else 0,
                            "top5": sizes[:5]},
        "split": split_info,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
