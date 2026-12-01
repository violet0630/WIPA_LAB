# -*- coding: utf-8 -*-
"""
实验二 · 任务 3 主流程：
  加载数据 → 构建 TransE/TransR + BPR 模型 → 训练（负采样）→
  验证集挑选最优检查点 → 测试集链接预测评估（MR/MRR/Hits@K，raw 与 filtered）
  → 保存结果与案例分析。

用法（在 LAB_02/ 目录下执行）：
  python -m src.KG_Link_Prediction_TransE.main_kg --data-dir data/freebase
"""
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.KG_Link_Prediction_TransE import metrics_kg
from src.KG_Link_Prediction_TransE.KG_embedding_model import build_model, bpr_loss
from src.KG_Link_Prediction_TransE.loader_kg import KGData, NegativeSampler, TriplesDataset
from src.KG_Link_Prediction_TransE.log_helper import create_logger
from src.KG_Link_Prediction_TransE.model_helper import save_checkpoint, load_checkpoint
from src.KG_Link_Prediction_TransE.parser_kg import parse_args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, sampler, optimizer, device, neg_mode, logger):
    model.train()
    total_loss, steps = 0.0, 0
    for pos in loader:
        pos = pos.numpy().astype(np.int64)
        neg = sampler.sample_negatives(pos, mode=neg_mode)      # 【负采样：替换尾实体】
        if neg.shape[0] != pos.shape[0]:
            pos = np.repeat(pos, neg.shape[0] // pos.shape[0], axis=0)
        h = torch.from_numpy(pos[:, 0]).to(device)
        r = torch.from_numpy(pos[:, 1]).to(device)
        t = torch.from_numpy(pos[:, 2]).to(device)
        hn = torch.from_numpy(neg[:, 0]).to(device)
        rn = torch.from_numpy(neg[:, 1]).to(device)
        tn = torch.from_numpy(neg[:, 2]).to(device)

        optimizer.zero_grad()
        pos_score = model.score(h, r, t)
        neg_score = model.score(hn, rn, tn)
        loss = bpr_loss(pos_score, neg_score)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1
    return total_loss / max(steps, 1)


def case_study(model, data, triples, device, n=10, topk=5, seed=0):
    """从测试集固定抽样 n 个三元组，展示尾实体预测 Top-K（供报告定性分析）。"""
    rng = random.Random(seed)
    idx = rng.sample(range(len(triples)), min(n, len(triples)))
    ent_ids = torch.arange(data.num_entities, device=device)
    rel_rev = {v: k for k, v in _relation_ids(data).items()}
    cases = []
    model.eval()
    with torch.no_grad():
        for i in idx:
            h, r, t = triples[i]
            scores = model.score_tail_candidates(
                torch.tensor([h], device=device),
                torch.tensor([r], device=device), ent_ids)[0]
            top = torch.topk(scores, topk).indices.cpu().tolist()
            rank = int((scores > scores[t]).sum().item()) + 1
            cases.append({"h": h, "r": r, "r_name": rel_rev.get(r, str(r)),
                          "true_t": t, "rank": rank, "topk": top})
    return cases


def _relation_ids(data):
    """从 relation2id.txt 读取关系名（若存在），用于案例分析可读性。"""
    path = os.path.join(data.data_dir, "relation2id.txt")
    d = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                i, name = line.strip().split("\t")
                d[int(i)] = name
    return d


def main():
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    out_dir = args.out_dir or os.path.join(args.data_dir, "runs", args.exp)
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger("kg", os.path.join(out_dir, "train.log"))

    set_seed(args.seed)
    logger.info(f"args: {vars(args)} | device: {device}")

    # ---------- 数据加载 ----------
    data = KGData(args.data_dir, add_reverse=args.add_reverse)
    n_ent, n_rel = data.num_entities, data.num_relations
    logger.info(f"entities={n_ent}, relations={n_rel}, "
                f"train={len(data.triples['train'])}, valid={len(data.triples['valid'])}, "
                f"test={len(data.triples['test'])}, add_reverse={args.add_reverse}")

    train_set = set(data.triples["train"])
    sampler = NegativeSampler(n_ent, data.true_tails("train"), train_set, seed=args.seed + 1)
    loader = DataLoader(TriplesDataset(data.triples["train"]), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers, drop_last=True)

    # ---------- 模型 ----------
    model = build_model(args, n_ent, n_rel).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"model={args.model}, dim={args.dim}, params={n_params:,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

    # ---------- 训练 ----------
    best_mrr, best_epoch = -1.0, -1
    history = []
    loss_history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, sampler, optimizer, device, args.neg_mode, logger)
        if epoch % 5 == 1 or epoch == args.epochs:
            logger.info(f"epoch {epoch}/{args.epochs} | loss={loss:.4f}")
        if epoch % 5 == 0:
            loss_history.append({"epoch": epoch, "loss": loss})
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            v = metrics_kg.evaluate(model, data, data.triples["valid"], device, filtered=True)
            logger.info(f"epoch {epoch} | valid MRR={v['MRR']:.4f} Hits@1={v['Hits@1']:.4f} "
                        f"Hits@3={v['Hits@3']:.4f} Hits@10={v['Hits@10']:.4f}")
            history.append({"epoch": epoch, "loss": loss, "valid": v})
            if v["MRR"] > best_mrr:
                best_mrr, best_epoch = v["MRR"], epoch
                save_checkpoint(os.path.join(out_dir, "checkpoint.pt"),
                                model, optimizer, epoch, args, best_mrr)
                logger.info(f"  -> best checkpoint (MRR={best_mrr:.4f})")
    logger.info(f"training done | best valid MRR={best_mrr:.4f} @ epoch {best_epoch}")

    # ---------- 测试评估 ----------
    load_checkpoint(os.path.join(out_dir, "checkpoint.pt"), model, optimizer, device)
    logger.info("evaluating on test set (filtered) ...")
    test_f = metrics_kg.evaluate(model, data, data.triples["test"], device, filtered=True)
    logger.info(f"test filtered | MR={test_f['MR']:.1f} MRR={test_f['MRR']:.4f} "
                f"Hits@1={test_f['Hits@1']:.4f} Hits@3={test_f['Hits@3']:.4f} "
                f"Hits@10={test_f['Hits@10']:.4f}")
    test_r = metrics_kg.evaluate(model, data, data.triples["test"], device, filtered=False)
    logger.info(f"test raw      | MR={test_r['MR']:.1f} MRR={test_r['MRR']:.4f} "
                f"Hits@1={test_r['Hits@1']:.4f} Hits@10={test_r['Hits@10']:.4f}")

    result = {"args": vars(args), "device": device, "best_epoch": best_epoch,
              "best_valid_mrr": best_mrr, "test_filtered": test_f, "test_raw": test_r,
              "history": history, "loss_history": loss_history}
    if not args.no_case_study:
        result["case_study"] = case_study(model, data, data.triples["test"], device)
        for c in result["case_study"]:
            logger.info(f"case: (h={c['h']}, r={c['r_name']}) true_t={c['true_t']} "
                        f"rank={c['rank']} top5={c['topk']}")
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"results saved -> {os.path.join(out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
