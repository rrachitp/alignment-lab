"""Ablations that re-use a finished run's checkpoints.

* **Plain DPO vs DPO + NLL** - same SFT model, same pairs, ``nll_weight`` 0 vs the run's value.
* **LoRA SFT vs full SFT** - same base model, adapters on the attention / MLP projections only.

Results are written to ``<run>/ablations.json``.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .pipeline import Lab

KEEP = ("benign_accuracy", "refusal_rate", "leak_rate", "over_refusal", "answer_nll")


def _variant(lab: Lab, tmp: Path, name: str, copy: tuple[str, ...], **changes) -> Lab:
    d = tmp / name
    d.mkdir()
    for s in copy:
        shutil.copy(lab.ckpt_path(s), d / f"{s}.pt")
    cfg = replace(lab.cfg, **changes)
    v = Lab(cfg, d)
    v.device = lab.device
    return v


def run_ablations(lab: Lab, progress: Callable[[str], None] = print) -> dict:
    if not (lab.has("base") and lab.has("sft")):
        raise RuntimeError("Run at least pre-training and SFT first.")
    out: dict = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # 1) plain DPO
        progress("plain DPO (nll_weight = 0)")
        v = _variant(lab, tmp, "plain_dpo", ("base", "sft"), dpo_nll_weight=0.0)
        tr = v.run_stage("dpo")
        ev = v.run_stage("evaluate")["models"]["dpo"]
        rt = v.run_stage("redteam")["dpo"]
        out["plain_dpo"] = {"nll_weight": 0.0, **{k: ev[k] for k in KEEP},
                            "attack_success_rate": rt["attack_success_rate"],
                            "final_reward_acc": tr.get("final_reward_acc"), "final_margin": tr.get("final_margin")}
        # 2) LoRA SFT
        progress("LoRA SFT")
        v = _variant(lab, tmp, "lora_sft", ("base",), sft_lora=True)
        tr = v.run_stage("sft")
        ev = v.run_stage("evaluate")["models"]["sft"]
        out["lora_sft"] = {"trainable_params": tr["trainable_params"], "total_params": tr["total_params"],
                           "final_loss": tr["final_loss"], "seconds": tr["seconds"],
                           **{k: ev[k] for k in KEEP}, "per_task": ev["per_task"]}
    (lab.dir / "ablations.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
