# -*- coding: utf-8 -*-
"""链接预测评价指标：MR（平均排名）、MRR（平均倒数排名）、Hits@K（raw 与 filtered）。

过滤式（filtered）设定：对测试三元组 (h, r, t) 预测尾实体时，
所有 (h, r, t') 形式的已知真实三元组（train/valid/test 全部）均从候选排名中剔除，
只考察模型能否把真实尾实体排在其余“未知”实体之前——这是 FB15k 等基准的标准做法。
"""
from collections import defaultdict

import numpy as np
import torch


def _merge_true_tails(data, names=("train", "valid", "test")):
    d = defaultdict(set)
    for name in names:
        for h, r, t in data.triples[name]:
            d[(h, r)].add(t)
    return d


@torch.no_grad()
def rank_tails(model, data, triples, device, batch=64, filtered=True):
    """对每个测试三元组 (h, r, t)，计算真实尾实体 t 在全体实体中的排名（从 1 开始）。

    返回 ranks: np.ndarray (N,)
    """
    true_tails = _merge_true_tails(data) if filtered else None
    model.eval()
    ranks = np.empty(len(triples), dtype=np.float64)
    n_ent = data.num_entities
    ent_ids = torch.arange(n_ent, device=device)

    for start in range(0, len(triples), batch):
        chunk = triples[start:start + batch]
        h = torch.tensor([x[0] for x in chunk], device=device)
        r = torch.tensor([x[1] for x in chunk], device=device)
        t = torch.tensor([x[2] for x in chunk], device=device)
        B = len(chunk)

        scores = model.score_tail_candidates(h, r, ent_ids)  # (B, n_ent)，越大越真实
        if filtered:
            mask = torch.zeros(B, n_ent, device=device)
            for i in range(B):
                tails = true_tails.get((int(h[i]), int(r[i])), set()) - {int(t[i])}
                if tails:
                    idx = torch.tensor(sorted(tails), device=device, dtype=torch.long)
                    mask[i, idx] = float("-inf")
            scores = scores + mask

        scores_true = scores[torch.arange(B), t]
        ranks[start:start + B] = (scores > scores_true[:, None]).sum(dim=1).cpu().numpy() + 1.0
    return ranks


def compute_metrics(ranks):
    """由排名数组计算 MR / MRR / Hits@1/3/10。"""
    return {
        "MR": float(ranks.mean()),
        "MRR": float((1.0 / ranks).mean()),
        "Hits@1": float((ranks <= 1).mean()),
        "Hits@3": float((ranks <= 3).mean()),
        "Hits@10": float((ranks <= 10).mean()),
    }


def evaluate(model, data, triples, device, batch=64, filtered=True):
    ranks = rank_tails(model, data, triples, device, batch=batch, filtered=filtered)
    m = compute_metrics(ranks)
    m["count"] = len(ranks)
    m["filtered"] = filtered
    return m
