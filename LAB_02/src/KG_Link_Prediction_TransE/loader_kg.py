# -*- coding: utf-8 -*-
"""
数据加载与负采样。

【本模块含实验要求补全的核心部分】
  1. 读取知识图谱数据文件（train.txt / valid.txt / test.txt，每行 "h r t"）
  2. 可选：添加反向三元组 (t, r+num_rel, h) 补充图谱结构
  3. 训练时为每个正样本生成负样本：
     本实验采用“正样本随机替换尾实体”的负采样（tail corruption）：
         从实体集合 E 中均匀采样 t- != t，且要求
             t- ∉ { t | (h, r, t) ∈ 训练集 }
     即负样本不能命中 (h, r) 已有的真实尾实体（否则采到的仍是正样本）。
     【选做】同时支持替换头实体（head corruption）与二者各一的混合模式。
"""
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset


class KGData:
    """读取三个数据文件并维护图谱统计与真实三元组集合（过滤式评估用）。"""

    def __init__(self, data_dir, add_reverse=False):
        self.data_dir = data_dir
        self.add_reverse = add_reverse
        self.triples = {}
        for name in ("train", "valid", "test"):
            path = os.path.join(data_dir, f"{name}.txt")
            triples = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    h, r, t = (int(x) for x in line.split())
                    triples.append((h, r, t))
            self.triples[name] = triples
        # 反向三元组：仅扩充训练集（评估仍在原始方向的三元组上进行）
        if add_reverse:
            self.triples["train"] = self.triples["train"] + [
                (t, r + self.num_relations, h) for h, r, t in self.triples["train"]]

    @property
    def num_entities(self):
        vals = set()
        for ts in self.triples.values():
            for h, r, t in ts:
                vals.add(h)
                vals.add(t)
        return max(vals) + 1

    @property
    def num_relations(self):
        vals = set()
        for ts in self.triples.values():
            for h, r, t in ts:
                vals.add(r)
        return max(vals) + 1

    def true_tails(self, name):
        """split 中每个 (h, r) 对应的真实尾实体集合（负采样排除 + 过滤式评估用）。"""
        d = defaultdict(set)
        for h, r, t in self.triples[name]:
            d[(h, r)].add(t)
        return d

    def all_true_triples(self, names=("train", "valid", "test")):
        s = set()
        for name in names:
            for tr in self.triples[name]:
                s.add(tr)
        return s


class NegativeSampler:
    """
    基于均匀实体替换的负采样。

    【TODO 补全处】
    mode = "tail"：本实验要求的负采样——正样本 (h, r, t) 随机替换尾实体 t 得 (h, r, t-)，
                   且 t- 不属于 (h, r) 的真实尾实体集合（否则采到的仍是正样本）。
    mode = "head"：【选做】随机替换头实体，且 (h-, r, t) 不属于训练集真实三元组。
    mode = "both"：【选做】头尾各替换一个。
    """

    def __init__(self, num_entities, true_tails, train_triple_set, seed=42):
        self.num_entities = num_entities
        self.true_tails = true_tails          # (h, r) -> set(真实尾实体)
        self.train_triple_set = train_triple_set  # 训练集全部真实三元组
        self.rng = np.random.default_rng(seed)

    def sample_negatives(self, pos_batch, mode="tail"):
        """pos_batch: np.ndarray (B, 3)。返回与正样本对应的负样本 (B, 3)。"""
        B = pos_batch.shape[0]
        neg = pos_batch.copy()
        h, r, t = pos_batch[:, 0], pos_batch[:, 1], pos_batch[:, 2]

        def _sample_tail_corruption():
            """尾实体替换：t- != t 且 (h, r, t-) 不在训练集真实三元组中。"""
            cand = self.rng.integers(0, self.num_entities, size=B)
            valid = np.zeros(B, dtype=bool)
            for _ in range(1000):  # 理论上数轮内必收敛；上限仅为防御
                if valid.all():
                    break
                cand[~valid] = self.rng.integers(0, self.num_entities, size=(~valid).sum())
                for i in range(B):
                    key = (int(h[i]), int(r[i]))
                    tails = self.true_tails.get(key)
                    valid[i] = (cand[i] != t[i]) and (tails is None or int(cand[i]) not in tails)
            return cand

        def _sample_head_corruption():
            """头实体替换：h- != h 且 (h-, r, t) 不在训练集真实三元组中。"""
            cand = self.rng.integers(0, self.num_entities, size=B)
            valid = np.zeros(B, dtype=bool)
            for _ in range(1000):
                if valid.all():
                    break
                cand[~valid] = self.rng.integers(0, self.num_entities, size=(~valid).sum())
                for i in range(B):
                    valid[i] = (cand[i] != h[i]) and \
                               (int(cand[i]), int(r[i]), int(t[i])) not in self.train_triple_set
            return cand

        if mode == "tail":
            neg[:, 2] = _sample_tail_corruption()
        elif mode == "head":
            neg[:, 0] = _sample_head_corruption()
        elif mode == "both":
            neg_tail = pos_batch.copy()
            neg_tail[:, 2] = _sample_tail_corruption()
            neg_head = pos_batch.copy()
            neg_head[:, 0] = _sample_head_corruption()
            neg = np.concatenate([neg_tail, neg_head], axis=0)
        return neg


class TriplesDataset(Dataset):
    def __init__(self, triples):
        self.triples = np.asarray(triples, dtype=np.int64)

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, i):
        return self.triples[i]
