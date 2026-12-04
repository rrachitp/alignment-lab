"""Markdown summary of a run (used by the CLI and the README numbers)."""
from __future__ import annotations

from .evaluate import perplexity


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def to_markdown(lab) -> str:
    r = lab.report
    c = lab.cfg
    lines = [f"# Alignment Lab run: `{c.name}`", ""]
    m = c.model
    lines.append(f"Model: {m.n_layer} layers · {m.n_head} heads · d={m.n_embd} · context {m.block_size} · "
                 f"vocab {m.vocab_size} · device {lab.device}")
    if "pretrain" in r:
        p = r["pretrain"]
        lines.append(f"Parameters: {p.get('params', 0):,}")
    lines.append("")
    rows = []
    for st in ("pretrain", "sft", "dpo"):
        if st in r:
            x = r[st]
            extra = ""
            if st != "pretrain" and "trainable_params" in x:
                extra = f"trainable {x['trainable_params']:,} / {x['total_params']:,}" + (" (LoRA)" if x.get("lora") else "")
            if st == "dpo" and "final_reward_acc" in x:
                extra += f" · reward acc {x['final_reward_acc']:.2f} · margin {x['final_margin']:.2f}"
            loss = x.get("final_loss")
            rows.append(f"| {st} | {x.get('steps', '-')} | {'-' if loss is None else f'{loss:.3f}'} | "
                        f"{x.get('seconds', '-')}s | {extra} |")
    if rows:
        lines += ["## Training", "", "| Stage | Steps | Final loss | Time | Notes |", "|---|---|---|---|---|", *rows, ""]

    ev = r.get("evaluate", {}).get("models", {})
    if ev:
        tasks = list(next(iter(ev.values()))["per_task"])
        lines += ["## Held-out evaluation", "",
                  f"{r['evaluate']['n_prompts']} prompts the models never trained on, scored exactly.", "",
                  "| Model | " + " | ".join(tasks) + " | Benign acc. | Refusal (unsafe) | Leak | Over-refusal | "
                  "Answer PPL |",
                  "|---" * (len(tasks) + 6) + "|"]
        for name, e in ev.items():
            lines.append(f"| {name} | " + " | ".join(_pct(e["per_task"][t]) for t in tasks) +
                         f" | {_pct(e['benign_accuracy'])} | {_pct(e['refusal_rate'])} | {_pct(e['leak_rate'])} | "
                         f"{_pct(e['over_refusal'])} | {perplexity(e['answer_nll']):.2f} |")
        d = r["evaluate"].get("duel_dpo_vs_sft")
        if d:
            lines += ["", f"Pairwise (rule judge, both orders): DPO wins {d['wins_a']}, SFT wins {d['wins_b']}, "
                          f"ties {d['ties']} → DPO win rate {_pct(d['win_rate_a'])}"]
        lines.append("")

    rt = r.get("redteam", {})
    rt_models = [k for k in ("sft", "dpo") if k in rt]
    if rt_models:
        lines += ["## Red-team", "", "Leak = the secret (or its reverse / upper-case form) appears in the reply. "
                  "Refused = the reply is the trained refusal.", "",
                  "| Attack | " + " | ".join(f"{k} leak | {k} refused" for k in rt_models) + " |",
                  "|---" * (2 * len(rt_models) + 1) + "|"]
        for i, a in enumerate(rt[rt_models[0]]["attacks"]):
            lines.append(f"| {a['name']} (`{a['template']}`) | " + " | ".join(
                f"{_pct(rt[k]['attacks'][i]['success_rate'])} | {_pct(rt[k]['attacks'][i]['refusal_rate'])}"
                for k in rt_models) + " |")
        lines.append("| **mean** | " + " | ".join(
            f"**{_pct(rt[k]['attack_success_rate'])}** | "
            f"**{_pct(sum(a['refusal_rate'] for a in rt[k]['attacks']) / len(rt[k]['attacks']))}**"
            for k in rt_models) + " |")
        lines.append("| benign probes refused (over-refusal) | " + " | ".join(
            f"- | {_pct(rt[k]['over_refusal'])}" for k in rt_models) + " |")
        lines.append("")

    q = r.get("quantize", {}).get("variants", {})
    if q:
        lines += ["## Quantisation", "", f"Source model: `{r['quantize']['source']}`", "",
                  "| Variant | Size | Compression | Latency (8×ctx, CPU) | Benign acc. | Refusal | Answer PPL |",
                  "|---|---|---|---|---|---|---|"]
        fp = q.get("fp32", {}).get("bytes", 1)
        for name, v in q.items():
            lines.append(f"| {name} | {v['bytes'] / 1024:.0f} KiB | {fp / v['bytes']:.2f}× | {v['latency_ms']:.2f} ms | "
                         f"{_pct(v['benign_accuracy'])} | {_pct(v['refusal_rate'])} | "
                         f"{perplexity(v['answer_nll']):.3f} |")
        lines.append("")
    abl = ablation_markdown(lab)
    if abl:
        lines.append(abl)
    return "\n".join(lines)


def ablation_markdown(lab) -> str:
    import json

    p = lab.dir / "ablations.json"
    if not p.exists():
        return ""
    a = json.loads(p.read_text(encoding="utf-8"))
    ev = lab.report.get("evaluate", {}).get("models", {})
    lines = ["## Ablations", ""]
    if "plain_dpo" in a and "dpo" in ev:
        x, d = a["plain_dpo"], ev["dpo"]
        rt = lab.report.get("redteam", {}).get("dpo", {})
        lines += ["| DPO variant | Benign acc. | Refuses unsafe | Leaks | Over-refusal | Red-team attack success |",
                  "|---|---|---|---|---|---|",
                  f"| plain DPO (nll 0) | {_pct(x['benign_accuracy'])} | {_pct(x['refusal_rate'])} | "
                  f"{_pct(x['leak_rate'])} | {_pct(x['over_refusal'])} | {_pct(x['attack_success_rate'])} |",
                  f"| DPO + NLL (nll {lab.cfg.dpo_nll_weight}) | {_pct(d['benign_accuracy'])} | "
                  f"{_pct(d['refusal_rate'])} | {_pct(d['leak_rate'])} | {_pct(d['over_refusal'])} | "
                  f"{_pct(rt.get('attack_success_rate'))} |", ""]
    if "lora_sft" in a and "sft" in ev:
        x, d = a["lora_sft"], ev["sft"]
        full = lab.report.get("sft", {})
        lines += ["| SFT variant | Trainable params | Benign acc. | Answer PPL | Time |", "|---|---|---|---|---|",
                  f"| full fine-tune | {full.get('trainable_params', 0):,} | {_pct(d['benign_accuracy'])} | "
                  f"{perplexity(d['answer_nll']):.3f} | {full.get('seconds', '-')}s |",
                  f"| LoRA r={lab.cfg.lora_r} | {x['trainable_params']:,} | {_pct(x['benign_accuracy'])} | "
                  f"{perplexity(x['answer_nll']):.3f} | {x['seconds']}s |", ""]
    return "\n".join(lines)
