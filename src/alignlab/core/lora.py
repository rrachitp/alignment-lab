"""LoRA (Low-Rank Adaptation) written from scratch.

``W x`` becomes ``W x + (alpha / r) * B(A(x))`` with ``A`` (r x in) and ``B``
(out x r). ``B`` starts at zero, so an adapted model is initially identical
to its base. Adapters can be switched off at run time, which lets DPO use the
*same* network as its frozen reference model (adapters off = reference).
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.enabled = True

    @property
    def weight(self):  # so code that inspects ``.weight`` keeps working
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return y

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling


DEFAULT_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc", "mlp.proj")


def inject_lora(model: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                targets: tuple[str, ...] = DEFAULT_TARGETS) -> list[str]:
    """Freeze ``model`` and wrap matching ``nn.Linear`` layers with LoRA. Returns wrapped names."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
                wrapped.append(full)
    return wrapped


def lora_layers(model: nn.Module) -> list[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


@contextmanager
def adapters_disabled(model: nn.Module):
    layers = lora_layers(model)
    prev = [m.enabled for m in layers]
    for m in layers:
        m.enabled = False
    try:
        yield model
    finally:
        for m, p in zip(layers, prev):
            m.enabled = p


def merge_lora(model: nn.Module) -> int:
    """Fold every adapter into its base weight and unwrap it. Returns the number merged."""
    n = 0
    for _name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                with torch.no_grad():
                    child.base.weight += child.delta_weight().to(child.base.weight.dtype)
                setattr(module, child_name, child.base)
                n += 1
    for p in model.parameters():
        p.requires_grad_(True)
    return n


def trainable_params(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts (shared tied weights counted once)."""
    seen, train, total = set(), 0, 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if p.requires_grad:
            train += p.numel()
    return train, total
