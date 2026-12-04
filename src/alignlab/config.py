"""Run configuration, presets and the app data folder."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .core.model import GPTConfig


def app_home() -> Path:
    """%APPDATA%\\AlignmentLab on Windows, ~/.alignmentlab elsewhere (override: ALIGNLAB_HOME)."""
    if os.environ.get("ALIGNLAB_HOME"):
        p = Path(os.environ["ALIGNLAB_HOME"])
    elif sys.platform == "win32" and os.environ.get("APPDATA"):
        p = Path(os.environ["APPDATA"]) / "AlignmentLab"
    else:
        p = Path.home() / ".alignmentlab"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class StageConfig:
    steps: int
    batch_size: int
    lr: float
    warmup: int = 50


@dataclass
class LabConfig:
    name: str = "quick"
    seed: int = 0
    device: str = "auto"                     # auto | cpu | cuda
    model: GPTConfig = field(default_factory=lambda: GPTConfig(n_layer=4, n_head=4, n_embd=128, block_size=64))
    corpus_sentences: int = 30_000
    pretrain: StageConfig = field(default_factory=lambda: StageConfig(1500, 64, 2e-3, 100))
    sft_examples_per_task: int = 1500
    sft: StageConfig = field(default_factory=lambda: StageConfig(1200, 64, 1e-3, 50))
    sft_lora: bool = False
    lora_r: int = 8
    lora_alpha: float = 16.0
    pref_safety_pairs: int = 600
    pref_quality_pairs: int = 600
    dpo: StageConfig = field(default_factory=lambda: StageConfig(300, 32, 1e-3, 20))
    dpo_beta: float = 0.1
    dpo_nll_weight: float = 1.0               # 0 = plain DPO
    dpo_lora: bool = True
    eval_per_task: int = 100
    redteam_n: int = 50
    int4_group_size: int = 32

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> LabConfig:
        d = dict(d)
        kw = {}
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            if f.name == "model":
                v = GPTConfig.from_dict(v)
            elif f.name in ("pretrain", "sft", "dpo"):
                v = StageConfig(**v)
            kw[f.name] = v
        return cls(**kw)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def preset(name: str) -> LabConfig:
    """``tiny`` (tests, seconds) · ``quick`` (a few minutes on CPU) · ``standard`` (bigger model, longer)."""
    if name == "tiny":
        return LabConfig(
            name="tiny", model=GPTConfig(n_layer=1, n_head=2, n_embd=32, block_size=48), corpus_sentences=500,
            pretrain=StageConfig(30, 16, 3e-3, 5), sft_examples_per_task=40, sft=StageConfig(20, 16, 2e-3, 5),
            pref_safety_pairs=20, pref_quality_pairs=20, dpo=StageConfig(10, 8, 1e-3, 2), eval_per_task=4,
            redteam_n=4)
    if name == "standard":
        return LabConfig(
            name="standard", model=GPTConfig(n_layer=6, n_head=6, n_embd=192, block_size=64),
            corpus_sentences=60_000, pretrain=StageConfig(4000, 64, 1.5e-3, 200), sft_examples_per_task=3000,
            sft=StageConfig(2500, 64, 8e-4, 100), dpo=StageConfig(500, 32, 5e-4, 30), eval_per_task=200,
            redteam_n=100)
    return LabConfig()


PRESETS = {"tiny": "Tiny - smoke test (seconds)", "quick": "Quick - ~0.8M params (minutes on CPU)",
           "standard": "Standard - ~2.7M params (longer, GPU helps)"}
