"""Import a base model trained with `minigpt-studio <https://github.com/rrachitp/minigpt-studio>`_.

Both projects use the same transformer layout, so every non-embedding weight
copies across directly. Character-level checkpoints are supported: rows of the
embedding matrix are copied for characters both vocabularies share; tokens the
base model never saw (digits, chat special tokens...) start from a fresh
random initialisation and are learned during SFT.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import ChatTokenizer


def import_minigpt_checkpoint(path: str | Path, tok: ChatTokenizer) -> tuple[GPT, dict]:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck or "experiment" not in ck:
        raise ValueError("Not a minigpt-studio checkpoint (expected keys 'model' and 'experiment').")
    tdict = ck.get("tokenizer", {})
    if tdict.get("type") != "char":
        raise ValueError("Only character-level minigpt-studio checkpoints can be imported "
                         f"(this one uses a '{tdict.get('type')}' tokenizer).")
    src_chars: list[str] = tdict["chars"]
    mcfg = dict(ck["experiment"]["model"])
    mcfg["vocab_size"] = tok.vocab_size
    mcfg["dropout"] = 0.0
    cfg = GPTConfig.from_dict(mcfg)
    model = GPT(cfg)
    src = ck["model"]
    dst = model.state_dict()
    copied = 0
    for k, v in src.items():
        if k in ("tok_emb.weight", "head.weight"):
            continue
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v.clone()
            copied += 1
    emb = dst["tok_emb.weight"]
    src_emb = src["tok_emb.weight"]
    shared = 0
    for i, ch in enumerate(src_chars):
        j = tok.stoi.get(ch)
        if j is not None and i < src_emb.shape[0]:
            emb[j] = src_emb[i]
            shared += 1
    dst["tok_emb.weight"] = emb
    if not cfg.tie_weights and "head.weight" in src:
        head = dst["head.weight"]
        for i, ch in enumerate(src_chars):
            j = tok.stoi.get(ch)
            if j is not None:
                head[j] = src["head.weight"][i]
        dst["head.weight"] = head
    model.load_state_dict(dst)
    info = {"tensors_copied": copied, "shared_tokens": shared, "new_tokens": tok.vocab_size - shared,
            "params": model.num_params(), "source_iter": ck.get("iter_num", 0)}
    return model.eval(), info
