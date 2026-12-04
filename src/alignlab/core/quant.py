"""Post-training weight quantisation (written from scratch).

* **INT8** - symmetric, one scale per output channel.
* **INT4** - symmetric, one scale per group of ``group_size`` input weights;
  two 4-bit values are packed into each byte, so the stored size is real.

Weights are stored quantised and de-quantised on the fly in ``forward``.
The tied embedding / output head is kept in full precision (it is shared,
and quantising it costs the most accuracy for the least saving on a small
vocabulary) - :func:`quantize_model` reports exactly how much was quantised.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from .lora import LoRALinear, merge_lora


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 tensor with values in [-8, 7] -> uint8 tensor with two values per byte."""
    flat = (q.flatten() + 8).to(torch.uint8)
    if flat.numel() % 2:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.uint8)])
    return flat[0::2] | (flat[1::2] << 4)


def _unpack_int4(packed: torch.Tensor, numel: int) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    return torch.stack([lo, hi], dim=1).flatten()[:numel]


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 32):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        w = linear.weight.detach().float()
        self.bits, self.group_size = bits, group_size
        self.out_features, self.in_features = w.shape
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        if bits == 8:
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale.half())
        else:
            gs = group_size
            pad = (-self.in_features) % gs
            wp = torch.nn.functional.pad(w, (0, pad)).view(self.out_features, -1, gs)
            scale = wp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            q = torch.clamp(torch.round(wp / scale), -8, 7).to(torch.int8)
            self._numel = q.numel()
            self._padded_in = self.in_features + pad
            self.register_buffer("qweight", _pack_int4(q))
            self.register_buffer("scale", scale.half())

    def dequantize(self) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.float() * self.scale.float()
        q = _unpack_int4(self.qweight, self._numel).view(self.out_features, -1, self.group_size).float()
        return (q * self.scale.float()).view(self.out_features, self._padded_in)[:, :self.in_features]

    @property
    def weight(self) -> torch.Tensor:
        return self.dequantize()

    def forward(self, x):
        return torch.nn.functional.linear(x, self.dequantize().to(x.dtype), self.bias)

    def storage_bytes(self) -> int:
        n = self.qweight.numel() * self.qweight.element_size() + self.scale.numel() * self.scale.element_size()
        if self.bias is not None:
            n += self.bias.numel() * 4
        return n


@dataclass
class QuantReport:
    bits: int
    fp32_bytes: int
    quant_bytes: int
    quantized_params: int
    total_params: int
    layer_errors: dict[str, float]     # relative Frobenius error per layer

    @property
    def compression(self) -> float:
        return self.fp32_bytes / max(1, self.quant_bytes)

    def to_dict(self) -> dict:
        return {"bits": self.bits, "fp32_bytes": self.fp32_bytes, "quant_bytes": self.quant_bytes,
                "compression": round(self.compression, 2), "quantized_params": self.quantized_params,
                "total_params": self.total_params, "layer_errors": self.layer_errors}


def model_bytes(model: nn.Module) -> int:
    """Actual storage of parameters + quantised buffers (tied weights counted once)."""
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel() * p.element_size()
    for m in model.modules():
        if isinstance(m, QuantLinear):
            n += m.qweight.numel() * m.qweight.element_size() + m.scale.numel() * m.scale.element_size()
    return n


def quantize_model(model: nn.Module, bits: int = 8, group_size: int = 32) -> tuple[nn.Module, QuantReport]:
    """Return a quantised copy of ``model`` (LoRA adapters are merged first)."""
    q = copy.deepcopy(model).cpu()
    if any(isinstance(m, LoRALinear) for m in q.modules()):
        merge_lora(q)
    fp32 = model_bytes(q)
    total = sum(p.numel() for p in {id(p): p for p in q.parameters()}.values())
    errors: dict[str, float] = {}
    qparams = 0
    for name, module in list(q.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and full != "head":
                ql = QuantLinear(child, bits, group_size)
                w = child.weight.detach().float()
                errors[full] = float((ql.dequantize() - w).norm() / w.norm().clamp_min(1e-12))
                qparams += w.numel()
                setattr(module, child_name, ql)
    q.eval()
    return q, QuantReport(bits, fp32, model_bytes(q), qparams, total, errors)


@torch.no_grad()
def latency_ms(model: nn.Module, block: int, vocab: int, batch: int = 8, reps: int = 20) -> float:
    """Median forward-pass latency for a (batch, block) input on CPU."""
    x = torch.randint(0, vocab, (batch, block))
    model.eval()
    for _ in range(3):
        model(x)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return times[len(times) // 2]
