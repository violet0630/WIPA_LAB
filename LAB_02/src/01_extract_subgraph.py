# -*- coding: utf-8 -*-
"""
实验二 · 任务 1 + 任务 2
Freebase 电影知识图谱子图抽取、质量过滤、ID 映射与 8:1:1 数据集划分。

子图抽取策略（两步式，均为流式单遍，内存可控）：
  step scan         全量扫描 freebase_douban.gz：
                    统计原始三元组总数与关系频次（不建全文件实体字典），
                    并做蓄水池抽样保存 sample.tsv，用于数据探索与报告统计。
  step collect      再次流式扫描：仅保留关系属于 film.* 领域且头尾实体均带
                    <http://rdf.freebase.com/ns/> 前缀的三元组 → 电影领域原料文件。
                    （等价于从完整图谱中切出"电影领域"子图，共约 500 万条）
  step build        从领域原料出发做迭代式质量过滤：
                    - 关系出现次数 >= --min-rel-count（如 20）
                    - 实体度数 >= 自动搜索出的阈值（按 --target-entities 逼近目标实体数）
                    再完成 ID 映射（从 0 开始的连续编号）与 8:1:1 划分，
                    并做训练集覆盖校验（valid/test 独有实体的三元组移入 train）。

用法（在 LAB_02/ 目录下执行）：
  python src/01_extract_subgraph.py --step scan    # 约 1 小时（全量 3.96 亿行）
  python src/01_extract_subgraph.py --step collect # 约 20-40 分钟
  python src/01_extract_subgraph.py --step build --target-entities 10000 --out data/freebase
  # 密度对比（选做）：放宽阈值得到更大更稀疏的子图（build 可反复执行，无需重扫）
  python src/01_extract_subgraph.py --step build --target-entities 25000 --out data/freebase_loose
"""
import argparse
import gzip
import json
import os
import random
import sys
from collections import Counter

NS = b"http://rdf.freebase.com/ns/"
NS_FILM = b"http://rdf.freebase.com/ns/film."


def short_uri(field):
    """'<http://rdf.freebase.com/ns/xxx>' -> 'xxx'；非该前缀则原样去尖括号。"""
    s = field.strip("<>")
    if s.startswith(NS.decode()):
        return s[len(NS):]
    return s


# ---------------------------------------------------------------- step scan
def parse_ntriple(line):
    fields = line.split()
    if len(fields) < 3:
        return None
    h, r, t = fields[0], fields[1], fields[2]
    for f in (h, r, t):
        if not (f.startswith("<") and f.endswith(">") and f.startswith(NS.decode(), 1)):
            return None
    return h[1 + len(NS):-1], r[1 + len(NS):-1], t[1 + len(NS):-1]


def scan(args):
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    total = valid = dropped = 0
    rel_counts = Counter()
    reservoir = []
    rng = random.Random(args.seed)
    print(f"[scan] 全量扫描 {args.gz}（流式，仅统计 + 蓄水池抽样）")
    with gzip.open(args.gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            total += 1
            parsed = parse_ntriple(line)
            if parsed is None:
                dropped += 1
                continue
            valid += 1
            h, r, t = parsed
            rel_counts[r] += 1
            if len(reservoir) < args.sample_size:
                reservoir.append((h, r, t))
            else:
                j = rng.randrange(valid)
                if j < args.sample_size:
                    reservoir[j] = (h, r, t)
            if total % 20_000_000 == 0:
                print(f"  ... scanned {total/1e6:.0f}M lines, rels={len(rel_counts)}", flush=True)
    stats = {"total_triples": total, "kept_ns_prefix": valid, "dropped_no_ns_prefix": dropped,
             "distinct_relations": len(rel_counts), "sample_size": len(reservoir), "seed": args.seed}
    with open(os.path.join(out_dir, "stats_full.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "sample.tsv"), "w", encoding="utf-8") as f:
        for h, r, t in reservoir:
            f.write(f"{h}\t{r}\t{t}\n")
    rel_freqs = sorted(rel_counts.values(), reverse=True)
    with open(os.path.join(out_dir, "rel_freqs_full.json"), "w", encoding="utf-8") as f:
        json.dump({"top": rel_freqs[:50], "num_rels": len(rel_freqs)}, f)
    print(f"[scan] done: total={total}, kept={valid}, dropped={dropped}, "
          f"rels={len(rel_counts)}, sample={len(reservoir)} -> {out_dir}")


# -------------------------------------------------------------- step collect
def collect(args):
    os.makedirs(args.out, exist_ok=True)
    total = film_kept = 0
    rel_counts = Counter()
    out_path = os.path.join(args.out, "collect_film.tsv")
    print(f"[collect] 扫描 {args.gz}，仅保留 film.* 领域三元组")
    with gzip.open(args.gz, "rb") as fin, open(out_path, "wb") as fout:
        for raw in fin:
            total += 1
            # 二进制快速路径：行首须为 ns 前缀，且关系位置含 ns/film.
            if not raw.startswith(b"<" + NS) or NS_FILM not in raw:
                continue
            fields = raw.split(b"\t")
            if len(fields) < 3:
                continue
            h, r, t = fields[0], fields[1], fields[2]
            if not (h.startswith(b"<") and h.endswith(b">")):
                continue
            if not (r.startswith(b"<") and r.endswith(b">") and r.startswith(NS_FILM, 1)):
                continue
            if not (t.startswith(b"<") and t.endswith(b">") and t.startswith(NS, 1)):
                continue
            fout.write(raw)
            rel_counts[r[1 + len(NS):-1].decode()] += 1
            film_kept += 1
            if total % 20_000_000 == 0:
                print(f"  ... scanned {total/1e6:.0f}M lines, kept {film_kept}", flush=True)
    with open(os.path.join(args.out, "collect_film_rel_counts.json"), "w", encoding="utf-8") as f:
        json.dump({"total_scanned": total, "film_kept": film_kept,
                   "rel_counts": dict(rel_counts.most_common()), }, f, ensure_ascii=False, indent=2)
    print(f"[collect] done: scanned={total}, film_kept={film_kept}, "
          f"film_rels={len(rel_counts)} -> {out_path}")


# ---------------------------------------------------------------- step build
def kcore_count(raw_path, tmp_path, min_rel_count, d, max_rounds=20):
    """对原料做迭代过滤（k-core 式）至不动点，返回 (triples, entities, relations)。

    每轮对本地文件流式扫描一次；内存仅需两个计数字典。
    """
    import shutil
    shutil.copyfile(raw_path, tmp_path)
    keep = None
    for rnd in range(max_rounds):
        rel_cnt = Counter()
        ent_deg = Counter()
        with open(tmp_path, encoding="utf-8") as f:
            for line in f:
                h, r, t = (short_uri(x) for x in line.strip().split("\t")[:3])
                rel_cnt[r] += 1
                ent_deg[h] += 1
                ent_deg[t] += 1
        cur = 0
        with open(tmp_path, encoding="utf-8") as f, open(tmp_path + ".keep", "w", encoding="utf-8") as fo:
            for line in f:
                h, r, t = (short_uri(x) for x in line.strip().split("\t")[:3])
                if rel_cnt[r] >= min_rel_count and \
                        ent_deg[h] >= d and ent_deg[t] >= d:
                    fo.write(f"{h}\t{r}\t{t}\n")
                    cur += 1
        os.replace(tmp_path + ".keep", tmp_path)
        ents = sum(1 for v in ent_deg.values() if v >= d)
        rels = sum(1 for v in rel_cnt.values() if v >= min_rel_count)
        if keep is not None and cur == keep:      # 不动点：本轮与上轮结果一致
            return cur, ents, rels
        keep = cur
        if cur == 0:
            return 0, 0, 0
    return keep, ents, rels


def build(args):
    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.raw, "collect_film.tsv")
    tmp_path = os.path.join(args.out, "_collect_filtered.tsv")
    print(f"[build] 原料 {raw_path} -> {args.out}")

    # 1) 原料规模统计
    rel_cnt = Counter()
    ent_deg = Counter()
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            h, r, t = line.strip().split("\t")[:3]
            rel_cnt[r] += 1
            ent_deg[h] += 1
            ent_deg[t] += 1
    n_raw = sum(rel_cnt.values())
    print(f"[build] 原料统计: triples={n_raw}, distinct_entities={len(ent_deg)}, "
          f"distinct_relations={len(rel_cnt)}")

    # 2) 自动搜索实体度阈值：迭代后实体数随阈值单调递减 → 二分搜索
    def final_size(d):
        triples, ents, rels = kcore_count(raw_path, tmp_path, args.min_rel_count, d)
        print(f"    degree>={d}: 迭代后 triples={triples}, entities={ents}, relations={rels}", flush=True)
        return triples, ents, rels

    if args.min_ent_degree is None:
        # 上界：用原料度数分布快速估计（一次扫描），找到能达标的阈值上界
        lo, hi = 1, 1
        for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]:
            if sum(1 for v in ent_deg.values() if v >= d) >= 3000:
                lo = d
            else:
                hi = d
                break
        else:
            hi = lo + 1
        best = None  # (d, ents) 中实体数最接近 target 且不超 target*1.3 的
        cache = {}

        def eval_d(d):
            if d not in cache:
                cache[d] = final_size(d)[1]
            return cache[d]

        for d in (lo, hi, (lo + hi) // 2):
            eval_d(d)
        # 维持不变量 eval(lo) >= target：迭代过滤可能使实体数远小于原料估计，需向下扩展 lo
        while eval_d(lo) < args.target_entities and lo > 1:
            lo = max(1, lo // 2)
        # 在 [lo, hi] 区间二分，目标：实体数最接近 target（eval 随 d 单调不增）
        while hi - lo > 1:
            mid = (lo + hi) // 2
            s = eval_d(mid)
            if s >= args.target_entities:
                lo = mid          # 实体数仍达标 → 阈值可再提高
            else:
                hi = mid          # 低于目标 → 阈值过高
        # 收尾：在 lo 附近 ±1 择优（选实体数最接近 target 的）
        cands = {d: eval_d(d) for d in sorted({max(1, lo - 1), lo, lo + 1, hi})}
        valid = {d: s for d, s in cands.items() if s >= 3000}
        if valid:
            chosen = min(valid, key=lambda d: abs(valid[d] - args.target_entities))
        else:
            chosen = min(cands, key=lambda d: abs(cands[d] - args.target_entities))
        print(f"[build] 选择实体度阈值 >= {chosen}（迭代后 {cands[chosen]} 个实体）")
    else:
        chosen = args.min_ent_degree
        final_size(chosen)

    # 3) 用选定的阈值生成最终过滤文件
    n_triples, n_ents_after, n_rels_after = kcore_count(raw_path, tmp_path,
                                                        args.min_rel_count, chosen)

    # 4) 读取过滤结果，映射 ID
    triples = []
    with open(tmp_path, encoding="utf-8") as f:
        for line in f:
            h, r, t = (short_uri(x) for x in line.strip().split("\t")[:3])
            triples.append((h, r, t))
    ents = sorted({e for h, r, t in triples for e in (h, t)})
    rels = sorted({r for _, r, _ in triples})
    if len(ents) < 3000:
        sys.exit(f"过滤后实体数 {len(ents)} 不满足实验要求（≥3000），请调低度阈值")
    print(f"[build] 过滤后: entities={len(ents)}, relations={len(rels)}, triples={len(triples)}, "
          f"avg_degree={2*len(triples)/len(ents):.2f}")

    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(rels)}
    id_triples = [(ent2id[h], rel2id[r], ent2id[t]) for h, r, t in triples]
    with open(os.path.join(args.out, "entity2id.txt"), "w", encoding="utf-8") as f:
        for e in ents:
            f.write(f"{ent2id[e]}\t{e}\n")
    with open(os.path.join(args.out, "relation2id.txt"), "w", encoding="utf-8") as f:
        for r in rels:
            f.write(f"{rel2id[r]}\t{r}\n")

    # 5) 8:1:1 划分 + 训练集覆盖校验
    rng = random.Random(args.seed)
    shuffled = list(id_triples)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train, n_valid = int(n * 0.8), int(n * 0.1)
    train, valid, test = shuffled[:n_train], shuffled[n_train:n_train + n_valid], shuffled[n_train + n_valid:]
    train_ents = {e for h, r, t in train for e in (h, t)}
    moved = 0
    for part in (valid, test):
        still = []
        for tr in part:
            if tr[0] in train_ents and tr[2] in train_ents:
                still.append(tr)
            else:
                train.append(tr)
                train_ents.add(tr[0])
                train_ents.add(tr[2])
                moved += 1
        part[:] = still

    def write_part(path, triples):
        with open(path, "w", encoding="utf-8") as f:
            for h, r, t in triples:
                f.write(f"{h} {r} {t}\n")

    write_part(os.path.join(args.out, "train.txt"), train)
    write_part(os.path.join(args.out, "valid.txt"), valid)
    write_part(os.path.join(args.out, "test.txt"), test)
    stats = {"num_entities": len(ents), "num_relations": len(rels),
             "num_triples": len(triples), "min_ent_degree": chosen,
             "min_rel_count": args.min_rel_count, "avg_degree": 2 * len(triples) / len(ents),
             "split": {"train": len(train), "valid": len(valid), "test": len(test),
                       "moved_to_train": moved},
             "target_entities": args.target_entities}
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    os.remove(tmp_path)
    print(f"[build] 完成 -> {args.out}: train={len(train)}, valid={len(valid)}, "
          f"test={len(test)}, moved={moved}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="build", choices=["scan", "collect", "build"])
    ap.add_argument("--gz", default="data/freebase_douban.gz")
    ap.add_argument("--raw", default="data/freebase", help="collect 原料目录（build 时读取其 collect_film.tsv）")
    ap.add_argument("--sample-size", type=int, default=1_200_000)
    ap.add_argument("--min-rel-count", type=int, default=20)
    ap.add_argument("--min-ent-degree", type=int, default=None,
                    help="实体最小度阈值；缺省按 --target-entities 自动搜索")
    ap.add_argument("--target-entities", type=int, default=10_000)
    ap.add_argument("--out", default="data/freebase")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.step == "scan":
        scan(args)
    elif args.step == "collect":
        collect(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
