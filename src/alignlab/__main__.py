"""Alignment Lab command line.

    python -m alignlab                              # launch the desktop app
    python -m alignlab run --preset quick           # whole pipeline
    python -m alignlab run --stages sft dpo         # selected stages
    python -m alignlab report --out report.md       # summary of a run
    python -m alignlab ablate                       # plain DPO vs DPO+NLL, LoRA vs full SFT
    python -m alignlab chat "reverse: hello" --model dpo
    python -m alignlab import-minigpt path/to/ckpt.pt
"""
from __future__ import annotations

import argparse
import sys


def _lab(args):
    from .config import app_home, preset
    from .core.pipeline import Lab

    from pathlib import Path

    run_dir = Path(args.run_dir) if args.run_dir else app_home() / "runs" / args.preset
    cfg = preset(args.preset)
    if getattr(args, "device", None):
        cfg.device = args.device
    if getattr(args, "lora_sft", False):
        cfg.sft_lora = True
    # `run` applies the chosen preset; other commands reuse the run's saved config
    keep_saved = args.cmd != "run" and (run_dir / "config.json").exists()
    return Lab(None if keep_saved else cfg, run_dir)


def _cli(argv: list[str]) -> int:
    from .core.pipeline import STAGES

    p = argparse.ArgumentParser(prog="alignlab", description="LLM post-training pipeline: pretrain → SFT → DPO → "
                                                              "evaluate → red-team → quantize.")
    p.add_argument("--preset", default="quick", choices=["tiny", "quick", "standard"])
    p.add_argument("--run-dir", default=None, help="Run folder (default: <data dir>/runs/<preset>)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run", help="Run pipeline stages")
    pr.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    pr.add_argument("--device", choices=["auto", "cpu", "cuda"])
    pr.add_argument("--lora-sft", action="store_true", help="Use LoRA for SFT as well (DPO always can)")
    pr.add_argument("--fresh", action="store_true", help="Delete previous checkpoints in the run folder first")
    rp = sub.add_parser("report", help="Print (or save) a run summary")
    rp.add_argument("--out", help="Write markdown to this file")
    ch = sub.add_parser("chat", help="Ask a trained model")
    ch.add_argument("prompt")
    ch.add_argument("--model", default="dpo", choices=["base", "sft", "dpo"])
    ch.add_argument("--temperature", type=float, default=0.0)
    sub.add_parser("ablate", help="Plain DPO vs DPO+NLL and LoRA vs full SFT, from this run's checkpoints")
    im = sub.add_parser("import-minigpt", help="Use a minigpt-studio char-level checkpoint as the base model")
    im.add_argument("path")
    args = p.parse_args(argv)
    lab = _lab(args)

    if args.cmd == "run":
        if args.fresh:
            lab.reset()
        print(f"Run folder: {lab.dir}  (device: {lab.device})")

        def metric(m):
            if m["step"] % max(1, lab.cfg.__dict__[m["stage"]].steps // 10) == 0:
                extra = f"  reward_acc {m['reward_acc']:.2f}  margin {m['margin']:.2f}" if "margin" in m else ""
                print(f"  [{m['stage']:>8}] step {m['step']:>5}  loss {m['loss']:.4f}{extra}")

        for s in args.stages:
            print(f"\n== {s}: ", end="", flush=True)
            res = lab.run_stage(s, on_metric=metric, progress=lambda i, n, m: print(m, end=" · ", flush=True))
            print(f"\n   done in {res['seconds']}s")
        from .core.report import to_markdown

        print("\n" + to_markdown(lab))
    elif args.cmd == "report":
        from .core.report import to_markdown

        md = to_markdown(lab)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(md)
            print(f"Report written to {args.out}")
        else:
            print(md)
    elif args.cmd == "chat":
        from .core.evaluate import respond

        if not lab.has(args.model):
            print(f"No '{args.model}' checkpoint in {lab.dir} - run the pipeline first.")
            return 1
        print(respond(lab.load_model(args.model), lab.tok, [args.prompt], temperature=args.temperature)[0])
    elif args.cmd == "ablate":
        from .core.ablation import run_ablations
        from .core.report import ablation_markdown

        run_ablations(lab, progress=lambda m: print(f"== {m}", flush=True))
        print(ablation_markdown(lab))
    elif args.cmd == "import-minigpt":
        info = lab.import_minigpt(args.path)
        print(f"Imported as base model: {info}")
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        return _cli(sys.argv[1:])
    from .ui.app import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
