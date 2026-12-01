# -*- coding: utf-8 -*-
"""模型的保存与加载：保存模型参数、从已有检查点恢复模型。"""
import os
import torch


def save_checkpoint(path, model, optimizer, epoch, args, best_mrr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "args": vars(args) if not isinstance(args, dict) else args,
        "best_mrr": best_mrr,
    }, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt
