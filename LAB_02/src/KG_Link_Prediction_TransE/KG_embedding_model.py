# -*- coding: utf-8 -*-
"""
知识图谱嵌入模型。

【本模块含实验要求补全的核心部分】
  1. 实体与关系的向量化表示（嵌入表）
  2. TransE / TransR 打分函数：
       TransE：f(h, r, t) = -‖h + r - t‖_p     （平移假设 h + r ≈ t）
       TransR：f(h, r, t) = -‖h·M_r + r - t·M_r‖_p （关系专属投影空间）
     本实验采用 BPR（pairwise）损失，其优化目标是“正样本得分显著高于负样本”，
     因此打分函数统一为“越大越真实”的似然得分：以距离的相反数作为得分，
     与实验说明中“正三元组得分提升、负三元组得分压低”的目标一致。
  3. BPR 损失函数：L_BPR = -Σ log σ(f(h,r,t) - f(h,r,t-))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransE(nn.Module):
    """平移嵌入模型：h + r ≈ t，得分 = -‖h + r - t‖_p（越大越真实）。"""

    def __init__(self, num_entities, num_relations, dim, p_norm=2, normalize=True):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.dim = dim
        self.p_norm = p_norm
        self.normalize = normalize
        self.entity_emb = nn.Embedding(num_entities, dim)
        self.relation_emb = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.relation_emb.weight)

    def score(self, h, r, t):
        """h/r/t: (B,) 索引或 (B, dim) 向量；返回 (B,) 得分。"""
        if h.dim() == 1:
            h = self.entity_emb(h)
            t = self.entity_emb(t)
        r = self.relation_emb(r) if r.dim() == 1 else r
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1)
            t = F.normalize(t, p=2, dim=-1)
        dist = torch.norm(h + r - t, p=self.p_norm, dim=-1)
        return -dist

    def score_tail_candidates(self, h_idx, r_idx, ent_ids):
        """对 (h_idx, r_idx) 批量计算与全部候选实体 ent_ids 的得分 (B, n_ent)。

        供链接预测排名与案例分析使用；用 cdist 融合内核避免显存爆炸。
        """
        h = self.entity_emb(h_idx)
        r = self.relation_emb(r_idx)
        t_all = self.entity_emb(ent_ids)
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1)
            t_all = F.normalize(t_all, p=2, dim=-1)
        dist = torch.cdist(h + r, t_all, p=self.p_norm)   # (B, n_ent)
        return -dist


class TransR(nn.Module):
    """
    【选做】TransR：实体在实体空间，经关系专属投影矩阵 M_r 映射到关系空间后平移。
    得分 = -‖h·M_r + r - t·M_r‖_p。M_r 初始化为单位阵（经典做法）。
    """

    def __init__(self, num_entities, num_relations, dim, p_norm=2, normalize=True):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.dim = dim
        self.p_norm = p_norm
        self.normalize = normalize
        self.entity_emb = nn.Embedding(num_entities, dim)
        self.relation_emb = nn.Embedding(num_relations, dim)
        self.transfer = nn.Parameter(torch.eye(dim).repeat(num_relations, 1, 1))
        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.relation_emb.weight)

    def score(self, h, r, t):
        """h/r/t: (B,) 索引张量；返回 (B,) 得分。"""
        r_idx = r
        h = self.entity_emb(h)
        t = self.entity_emb(t)
        r = self.relation_emb(r)
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1)
            t = F.normalize(t, p=2, dim=-1)
        M_sel = self.transfer[r_idx]
        h_proj = torch.bmm(M_sel, h.unsqueeze(-1)).squeeze(-1)
        t_proj = torch.bmm(M_sel, t.unsqueeze(-1)).squeeze(-1)
        dist = torch.norm(h_proj + r - t_proj, p=self.p_norm, dim=-1)
        return -dist

    def score_tail_candidates(self, h_idx, r_idx, ent_ids):
        """TransR 排名：候选实体经同一关系投影矩阵映射后计算平移距离。"""
        h = self.entity_emb(h_idx)
        r = self.relation_emb(r_idx)
        t_all = self.entity_emb(ent_ids)
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1)
            t_all = F.normalize(t_all, p=2, dim=-1)
        M_sel = self.transfer[r_idx]                          # (B, dim, dim)
        h_proj = torch.bmm(M_sel, h.unsqueeze(-1)).squeeze(-1)          # (B, dim)
        t_all_proj = torch.einsum("ed,bdk->bek", t_all, M_sel)          # (B, n_ent, dim)
        dist = torch.norm((h_proj + r)[:, None, :] - t_all_proj,
                          p=self.p_norm, dim=-1)                        # (B, n_ent)
        return -dist


def bpr_loss(pos_scores, neg_scores):
    """
    BPR（pairwise）损失：
        L_BPR = -Σ log σ(f(h_i, r_i, t_i) - f(h_i, r_i, t_i-))
    最小化该损失等价于让正样本得分显著高于其负样本得分。
    """
    return -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-12).mean()


def build_model(args, num_entities, num_relations):
    if args.model == "transe":
        return TransE(num_entities, num_relations, args.dim, args.p_norm, bool(args.normalize))
    return TransR(num_entities, num_relations, args.dim, args.p_norm, bool(args.normalize))
