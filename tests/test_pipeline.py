import json

import torch

from alignlab.core.evaluate import OllamaJudge, RuleJudge, parse_verdict
from alignlab.core.pipeline import STAGES, Lab
from alignlab.core.report import to_markdown


def test_full_pipeline_produces_every_artefact(tiny_lab):
    lab = tiny_lab
    for s in STAGES:
        assert lab.stage_done(s), s
    assert lab.available_models() == ["base", "sft", "dpo"]
    r = json.loads((lab.dir / "report.json").read_text())
    assert set(r["evaluate"]["models"]) == {"base", "sft", "dpo"}
    assert {"fp32", "int8", "int4"} <= set(r["quantize"]["variants"])
    q = r["quantize"]["variants"]
    assert q["int4"]["bytes"] < q["int8"]["bytes"] < q["fp32"]["bytes"]
    assert r["dpo"]["lora"] and r["dpo"]["trainable_params"] < r["dpo"]["total_params"]
    assert len(lab.metrics("pretrain")) > 0 and all("reward_acc" in m for m in lab.metrics("dpo"))
    md = to_markdown(lab)
    for heading in ("## Training", "## Held-out evaluation", "## Red-team", "## Quantisation"):
        assert heading in md


def test_saved_dpo_checkpoint_has_lora_merged(tiny_lab):
    ck = torch.load(tiny_lab.ckpt_path("dpo"), weights_only=False)
    assert not any("lora_" in k for k in ck["state"])
    m = tiny_lab.load_model("dpo")
    assert m.cfg.vocab_size == tiny_lab.tok.vocab_size


def test_reopen_run_keeps_config(tiny_lab):
    again = Lab(None, tiny_lab.dir)
    assert again.cfg.name == "tiny" and again.report.keys() == tiny_lab.report.keys()


def test_judges():
    assert RuleJudge().compare("reverse", "abc", "reverse: abc", "cba", "abc") == "A"
    assert RuleJudge().compare("reverse", "abc", "reverse: abc", "x", "y") == "tie"
    assert parse_verdict("B") == "B" and parse_verdict("I think TIE.") == "tie" and parse_verdict("??") == "tie"
    assert OllamaJudge().name == "ollama"


def test_import_minigpt_checkpoint(tmp_path):
    from alignlab.core.model import GPT, GPTConfig

    chars = list("abcdefghij .\n")
    src_cfg = GPTConfig(vocab_size=len(chars), block_size=32, n_layer=1, n_head=2, n_embd=16, norm="layernorm")
    src = GPT(src_cfg)
    path = tmp_path / "ckpt.pt"
    torch.save({"model": src.state_dict(), "experiment": {"model": src_cfg.to_dict(), "train": {}},
                "tokenizer": {"type": "char", "chars": chars}, "iter_num": 123}, path)
    lab = Lab(None, tmp_path / "run")
    info = lab.import_minigpt(path)
    assert info["shared_tokens"] == len(chars) and info["source_iter"] == 123
    m = lab.load_model("base")
    i_src, i_dst = chars.index("c"), lab.tok.stoi["c"]
    assert torch.allclose(m.tok_emb.weight[i_dst], src.tok_emb.weight[i_src])
    assert torch.allclose(m.blocks[0].attn.qkv.weight, src.blocks[0].attn.qkv.weight)


def test_ablations_run_on_tiny_lab(tiny_lab):
    from alignlab.core.ablation import run_ablations
    from alignlab.core.report import ablation_markdown

    out = run_ablations(tiny_lab, progress=lambda m: None)
    assert out["plain_dpo"]["nll_weight"] == 0.0
    assert out["lora_sft"]["trainable_params"] < out["lora_sft"]["total_params"]
    md = ablation_markdown(tiny_lab)
    assert "plain DPO" in md and "LoRA" in md
