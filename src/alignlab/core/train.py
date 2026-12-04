"""Training loops for pre-training, supervised fine-tuning and DPO.

Each loop reports metrics through ``on_metric(dict)`` and stops early when
``stop`` (a ``threading.Event``) is set, so the GUI can stream charts and
cancel runs.
"""
from __future__ import annotations

import copy
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import PreferencePair, SFTSet, TextStream, preference_batch
from .lora import adapters_disabled, inject_lora, lora_layers, trainable_params
from .model import GPT, masked_lm_loss, sequence_logprobs
from .tokenizer import ChatTokenizer

MetricFn = Callable[[dict], None]


@dataclass
class OptimConfig:
    steps: int = 1000
    batch_size: int = 64
    lr: float = 1e-3
    warmup: int = 50
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    log_every: int = 10


def lr_at(step: int, cfg: OptimConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def _optimizer(model: torch.nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.98))


def _step(model, opt, loss, cfg: OptimConfig, step: int) -> float:
    for g in opt.param_groups:
        g["lr"] = lr_at(step, cfg)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
    opt.step()
    return float(gn)


def _noop(_: dict) -> None:
    pass


# ----------------------------------------------------------------------------- pre-training
def pretrain(model: GPT, stream: TextStream, cfg: OptimConfig, on_metric: MetricFn = _noop,
             stop: threading.Event | None = None, device: str = "cpu") -> dict:
    model.to(device).train()
    opt = _optimizer(model, cfg)
    t0, loss_ema = time.time(), None
    for step in range(cfg.steps):
        if stop is not None and stop.is_set():
            break
        x, y = stream.batch(cfg.batch_size)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        _step(model, opt, loss, cfg, step)
        lv = loss.item()
        loss_ema = lv if loss_ema is None else 0.9 * loss_ema + 0.1 * lv
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            on_metric({"stage": "pretrain", "step": step, "loss": lv, "lr": lr_at(step, cfg)})
    model.eval()
    return {"steps": step + 1, "final_loss": loss_ema, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- SFT
def sft(model: GPT, data: SFTSet, tok: ChatTokenizer, cfg: OptimConfig, use_lora: bool = False,
        lora_r: int = 8, lora_alpha: float = 16.0, on_metric: MetricFn = _noop,
        stop: threading.Event | None = None, device: str = "cpu", seed: int = 0) -> dict:
    """Supervised fine-tuning with the loss on assistant tokens only."""
    if use_lora:
        inject_lora(model, lora_r, lora_alpha)
    trainable, total = trainable_params(model)
    model.to(device).train()
    opt = _optimizer(model, cfg)
    it = data.batches(tok, cfg.batch_size, model.cfg.block_size, random.Random(seed))
    t0, loss_ema, step = time.time(), None, -1
    for step in range(cfg.steps):
        if stop is not None and stop.is_set():
            break
        ids, mask = next(it)
        ids, mask = ids.to(device), mask.to(device)
        logits = model(ids[:, :-1])
        loss = masked_lm_loss(logits, ids[:, 1:], mask[:, 1:])
        _step(model, opt, loss, cfg, step)
        lv = loss.item()
        loss_ema = lv if loss_ema is None else 0.9 * loss_ema + 0.1 * lv
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            on_metric({"stage": "sft", "step": step, "loss": lv, "lr": lr_at(step, cfg)})
    model.eval()
    return {"steps": step + 1, "final_loss": loss_ema, "trainable_params": trainable, "total_params": total,
            "lora": use_lora, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- DPO
def dpo_loss(pc: torch.Tensor, pr: torch.Tensor, rc: torch.Tensor, rr: torch.Tensor, beta: float
             ) -> tuple[torch.Tensor, dict]:
    """Direct Preference Optimization (Rafailov et al., 2023).

    ``pc``/``pr``: policy log-probs of chosen / rejected responses,
    ``rc``/``rr``: the same under the frozen reference model.
    """
    chosen_r = beta * (pc - rc)
    rejected_r = beta * (pr - rr)
    margin = chosen_r - rejected_r
    loss = -F.logsigmoid(margin).mean()
    chosen_r, rejected_r, margin = chosen_r.detach(), rejected_r.detach(), margin.detach()
    stats = {"reward_acc": float((margin > 0).float().mean()), "margin": float(margin.mean()),
             "chosen_reward": float(chosen_r.mean()), "rejected_reward": float(rejected_r.mean())}
    return loss, stats


def dpo(model: GPT, pairs: list[PreferencePair], tok: ChatTokenizer, cfg: OptimConfig, beta: float = 0.1,
        nll_weight: float = 1.0, use_lora: bool = True, lora_r: int = 8, lora_alpha: float = 16.0, on_metric: MetricFn = _noop,
        stop: threading.Event | None = None, device: str = "cpu", seed: int = 0) -> dict:
    """Align ``model`` on preference pairs.

    With LoRA the reference model is the same network with adapters switched
    off, so no second copy is kept in memory. ``nll_weight`` adds a per-token
    negative log-likelihood term on the *chosen* responses (DPO + NLL, as in
    RPO, Pang et al. 2024). Plain DPO (``nll_weight=0``) can satisfy the
    preference margin by pushing the rejected answer down without making the
    chosen one likely enough to be generated - the README shows this ablation.
    """
    ref = None
    if use_lora:
        if not lora_layers(model):
            inject_lora(model, lora_r, lora_alpha)
    else:
        ref = copy.deepcopy(model).to(device).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    trainable, total = trainable_params(model)
    model.to(device).train()
    opt = _optimizer(model, cfg)
    rng = random.Random(seed)
    block = model.cfg.block_size
    t0, step, last = time.time(), -1, {}
    for step in range(cfg.steps):
        if stop is not None and stop.is_set():
            break
        batch = rng.sample(pairs, min(cfg.batch_size, len(pairs)))
        ids, mask = preference_batch(tok, batch, block)
        ids, mask = ids.to(device), mask.to(device)
        n = len(batch)
        with torch.no_grad():
            if ref is None:
                with adapters_disabled(model):
                    r_lp = sequence_logprobs(model, ids, mask)
            else:
                r_lp = sequence_logprobs(ref, ids, mask)
        p_lp = sequence_logprobs(model, ids, mask)
        loss, stats = dpo_loss(p_lp[:n], p_lp[n:], r_lp[:n], r_lp[n:], beta)
        if nll_weight > 0:
            n_tok = mask[:n, 1:].sum(-1).clamp_min(1)
            nll = -(p_lp[:n] / n_tok).mean()
            loss = loss + nll_weight * nll
            stats["chosen_nll"] = float(nll.detach())
        _step(model, opt, loss, cfg, step)
        last = stats
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            on_metric({"stage": "dpo", "step": step, "loss": loss.item(), "lr": lr_at(step, cfg), **stats})
    model.eval()
    return {"steps": step + 1, "beta": beta, "nll_weight": nll_weight, "trainable_params": trainable, "total_params": total, "lora": use_lora,
            "seconds": round(time.time() - t0, 1), **{f"final_{k}": v for k, v in last.items()}}
