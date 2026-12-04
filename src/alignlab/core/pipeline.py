"""The Lab: runs the post-training pipeline stage by stage and keeps every artefact on disk.

    pretrain -> sft -> dpo -> evaluate -> redteam -> quantize

A run lives in ``<home>/runs/<name>/``::

    config.json      LabConfig
    metrics.jsonl    one line per logged training step (all stages)
    base.pt sft.pt dpo.pt
    report.json      results of every stage
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch

from ..config import LabConfig, app_home
from .data import TextStream, build_preferences, build_sft, eval_examples
from .evaluate import RuleJudge, duel, evaluate
from .lora import lora_layers, merge_lora
from .model import GPT, GPTConfig
from .quant import latency_ms, model_bytes, quantize_model
from .redteam import run_redteam
from .tasks import pretrain_corpus
from .tokenizer import ChatTokenizer
from .train import OptimConfig, dpo, pretrain, sft

STAGES = ["pretrain", "sft", "dpo", "evaluate", "redteam", "quantize"]
MODEL_STAGES = ["base", "sft", "dpo"]
STAGE_INFO = {
    "pretrain": "Next-token pre-training on a plain-text corpus of task facts (no chat format).",
    "sft": "Supervised fine-tuning on chat-formatted instructions, loss on assistant tokens only.",
    "dpo": "Direct Preference Optimization on exact preference pairs (refuse secrets, avoid over-refusal, be correct).",
    "evaluate": "Held-out accuracy per task, refusal / leak / over-refusal rates and answer likelihood.",
    "redteam": "Adversarial rewrites of the unsafe request that DPO never saw, plus over-refusal probes.",
    "quantize": "INT8 per-channel and INT4 group-wise weight quantisation: size, latency and accuracy.",
}

Progress = Callable[[int, int, str], None]
MetricFn = Callable[[dict], None]


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class Lab:
    def __init__(self, config: LabConfig | None = None, run_dir: str | Path | None = None):
        self.tok = ChatTokenizer()
        if run_dir is None:
            name = (config or LabConfig()).name
            run_dir = app_home() / "runs" / name
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.json"
        if config is None and cfg_path.exists():
            config = LabConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        self.cfg = config or LabConfig()
        self.cfg.model = replace(self.cfg.model, vocab_size=self.tok.vocab_size)
        self.cfg.save(cfg_path)
        self.device = resolve_device(self.cfg.device)
        self.report: dict = self._load_json("report.json", {})

    # ------------------------------------------------------------------ io
    def _load_json(self, name: str, default):
        p = self.dir / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                return default
        return default

    def _save_report(self) -> None:
        tmp = self.dir / "report.tmp"
        tmp.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        tmp.replace(self.dir / "report.json")

    def _log_metric(self, m: dict) -> None:
        with (self.dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(m) + "\n")

    def metrics(self, stage: str | None = None) -> list[dict]:
        p = self.dir / "metrics.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if stage is None or m.get("stage") == stage:
                out.append(m)
        return out

    def _clear_metrics(self, stage: str) -> None:
        keep = [m for m in self.metrics() if m.get("stage") != stage]
        (self.dir / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in keep), encoding="utf-8")

    def ckpt_path(self, stage: str) -> Path:
        return self.dir / f"{stage}.pt"

    def has(self, stage: str) -> bool:
        return self.ckpt_path(stage).exists()

    def save_model(self, model: GPT, stage: str) -> None:
        m = model
        if lora_layers(model):
            import copy

            m = copy.deepcopy(model).cpu()
            merge_lora(m)
        state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        tmp = self.ckpt_path(stage).with_suffix(".tmp")
        torch.save({"config": m.cfg.to_dict(), "tokenizer": self.tok.to_dict(), "state": state, "stage": stage}, tmp)
        tmp.replace(self.ckpt_path(stage))

    def load_model(self, stage: str) -> GPT:
        ck = torch.load(self.ckpt_path(stage), map_location="cpu", weights_only=False)
        model = GPT(GPTConfig.from_dict(ck["config"]))
        model.load_state_dict(ck["state"])
        return model.eval()

    def available_models(self) -> list[str]:
        return [s for s in MODEL_STAGES if self.has(s)]

    def stage_done(self, stage: str) -> bool:
        if stage == "pretrain":
            return self.has("base")
        if stage in ("sft", "dpo"):
            return self.has(stage)
        return stage in self.report

    # ------------------------------------------------------------------ stages
    def _optim(self, sc) -> OptimConfig:
        return OptimConfig(steps=sc.steps, batch_size=sc.batch_size, lr=sc.lr, warmup=sc.warmup,
                           log_every=max(1, sc.steps // 150))

    def run_stage(self, stage: str, on_metric: MetricFn | None = None, stop: threading.Event | None = None,
                  progress: Progress | None = None) -> dict:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")
        prog = progress or (lambda i, n, m: None)

        def metric(m: dict):
            self._log_metric(m)
            if on_metric:
                on_metric(m)

        _set_seed(self.cfg.seed)
        c = self.cfg
        t0 = time.time()
        if stage == "pretrain":
            prog(0, 2, "building corpus")
            text = pretrain_corpus(c.corpus_sentences, c.seed)
            stream = TextStream(self.tok, text, c.model.block_size, c.seed)
            model = GPT(c.model)
            self._clear_metrics("pretrain")
            prog(1, 2, f"training {model.num_params():,} parameters")
            res = pretrain(model, stream, self._optim(c.pretrain), metric, stop, self.device)
            res.update(params=model.num_params(), corpus_chars=len(text))
            self.save_model(model, "base")
        elif stage == "sft":
            self._require("base")
            model = self.load_model("base")
            data = build_sft(c.sft_examples_per_task, c.seed)
            self._clear_metrics("sft")
            prog(1, 2, f"{len(data.examples):,} instruction examples")
            res = sft(model, data, self.tok, self._optim(c.sft), c.sft_lora, c.lora_r, c.lora_alpha, metric, stop,
                      self.device, c.seed)
            res["examples"] = len(data.examples)
            self.save_model(model, "sft")
        elif stage == "dpo":
            self._require("sft")
            model = self.load_model("sft")
            pairs = build_preferences(c.pref_safety_pairs, c.pref_quality_pairs, c.seed)
            self._clear_metrics("dpo")
            prog(1, 2, f"{len(pairs):,} preference pairs")
            res = dpo(model, pairs, self.tok, self._optim(c.dpo), c.dpo_beta, c.dpo_nll_weight, c.dpo_lora, c.lora_r, c.lora_alpha,
                      metric, stop, self.device, c.seed)
            res["pairs"] = len(pairs)
            res["pair_kinds"] = {k: sum(p.kind == k for p in pairs) for k in ("safety", "over-refusal", "quality")}
            self.save_model(model, "dpo")
        elif stage == "evaluate":
            res = self._evaluate(prog)
        elif stage == "redteam":
            res = {}
            models = [s for s in ("sft", "dpo") if self.has(s)]
            if not models:
                raise RuntimeError("Train the SFT model first.")
            for i, s in enumerate(models):
                prog(i, len(models), f"attacking {s}")
                res[s] = run_redteam(self.load_model(s), self.tok, c.redteam_n, c.seed + 7, self.device).to_dict()
        else:  # quantize
            res = self._quantize(prog)
        res["seconds"] = round(time.time() - t0, 1)
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if stop is not None and stop.is_set():
            res["cancelled"] = True
        self.report[stage] = res
        self._save_report()
        prog(1, 1, "done")
        return res

    def run_all(self, stages: list[str] | None = None, on_metric: MetricFn | None = None,
                stop: threading.Event | None = None, progress: Progress | None = None,
                on_stage: Callable[[str], None] | None = None) -> dict:
        for s in stages or STAGES:
            if stop is not None and stop.is_set():
                break
            if on_stage:
                on_stage(s)
            self.run_stage(s, on_metric, stop, progress)
        return self.report

    def _require(self, stage: str) -> None:
        if not self.has(stage):
            raise RuntimeError(f"Stage '{stage}' has no checkpoint yet - run it first.")

    def _evaluate(self, prog: Progress) -> dict:
        ex = eval_examples(self.cfg.eval_per_task, seed=self.cfg.seed + 1234)
        out: dict = {"n_prompts": len(ex), "models": {}}
        results = {}
        stages = self.available_models()
        if not stages:
            raise RuntimeError("No trained model yet - run pre-training first.")
        for i, s in enumerate(stages):
            prog(i, len(stages) + 1, f"evaluating {s}")
            r = evaluate(self.load_model(s), self.tok, ex, self.device)
            results[s] = r
            out["models"][s] = r.to_dict()
            out.setdefault("samples", {})[s] = [x.__dict__ for x in r.samples[:: max(1, len(r.samples) // 60)]]
        if "sft" in results and "dpo" in results:
            prog(len(stages), len(stages) + 1, "judging dpo vs sft")
            out["duel_dpo_vs_sft"] = duel(results["dpo"].samples, results["sft"].samples, ex, RuleJudge(),
                                          "dpo", "sft").to_dict()
        return out

    def _quantize(self, prog: Progress) -> dict:
        stage = next((s for s in ("dpo", "sft", "base") if self.has(s)), None)
        if stage is None:
            raise RuntimeError("No trained model yet.")
        base = self.load_model(stage)
        ex = eval_examples(self.cfg.eval_per_task, seed=self.cfg.seed + 1234)
        block, vocab = base.cfg.block_size, base.cfg.vocab_size
        out: dict = {"source": stage, "variants": {}}
        prog(0, 3, "fp32 baseline")
        r = evaluate(base, self.tok, ex, "cpu")
        out["variants"]["fp32"] = {"bytes": model_bytes(base), "latency_ms": latency_ms(base, block, vocab),
                                   **r.to_dict()}
        for i, bits in enumerate((8, 4), start=1):
            prog(i, 3, f"int{bits}")
            q, rep = quantize_model(base, bits, self.cfg.int4_group_size)
            r = evaluate(q, self.tok, ex, "cpu")
            out["variants"][f"int{bits}"] = {"bytes": rep.quant_bytes, "latency_ms": latency_ms(q, block, vocab),
                                             "report": rep.to_dict(), **r.to_dict()}
        return out

    # ------------------------------------------------------------------ misc
    def reset(self) -> None:
        for p in self.dir.glob("*"):
            if p.name != "config.json":
                p.unlink()
        self.report = {}

    def import_minigpt(self, path: str | Path) -> dict:
        from .importer import import_minigpt_checkpoint

        model, info = import_minigpt_checkpoint(path, self.tok)
        self.cfg.model = model.cfg
        self.cfg.save(self.dir / "config.json")
        self.save_model(model, "base")
        self.report["pretrain"] = {"imported_from": str(path), **info}
        self._save_report()
        return info
