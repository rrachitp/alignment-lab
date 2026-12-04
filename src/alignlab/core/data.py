"""Turn task examples into training tensors for each stage."""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from .tasks import BENIGN, REFUSAL, TASKS, UNSAFE, Example, corrupt, make_examples
from .tokenizer import ChatTokenizer


# ----------------------------------------------------------------------------- pre-training
class TextStream:
    """Random fixed-length windows from one long token stream (next-token prediction)."""

    def __init__(self, tok: ChatTokenizer, text: str, block: int, seed: int = 0):
        self.ids = torch.tensor(tok.encode(text), dtype=torch.long)
        self.block = block
        self.g = torch.Generator().manual_seed(seed)

    def batch(self, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, len(self.ids) - self.block - 1, (bs,), generator=self.g)
        x = torch.stack([self.ids[i:i + self.block] for i in ix])
        y = torch.stack([self.ids[i + 1:i + 1 + self.block] for i in ix])
        return x, y


# ----------------------------------------------------------------------------- chat sequences
def encode_chat(tok: ChatTokenizer, prompt: str, response: str) -> tuple[list[int], list[int]]:
    """Token ids and a mask marking the response tokens (incl. ``<|eos|>``)."""
    p = tok.encode(tok.prompt(prompt))
    r = tok.encode(response) + [tok.eos_id]
    return p + r, [0] * len(p) + [1] * len(r)


def pad_batch(seqs: list[list[int]], masks: list[list[int]], pad_id: int, block: int
              ) -> tuple[torch.Tensor, torch.Tensor]:
    T = min(block + 1, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    m = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, (s, mk) in enumerate(zip(seqs, masks)):
        s, mk = s[:T], mk[:T]
        ids[i, :len(s)] = torch.tensor(s)
        m[i, :len(mk)] = torch.tensor(mk)
    return ids, m


@dataclass
class SFTSet:
    examples: list[Example]

    def batches(self, tok: ChatTokenizer, bs: int, block: int, rng: random.Random):
        """Infinite iterator of (ids, response_mask) batches."""
        while True:
            items = rng.sample(self.examples, min(bs, len(self.examples)))
            enc = [encode_chat(tok, e.prompt, e.answer) for e in items]
            yield pad_batch([e[0] for e in enc], [e[1] for e in enc], tok.pad_id, block)


def build_sft(n_per_task: int, seed: int, include_unsafe: bool = True) -> SFTSet:
    """Instruction data for a *helpful-only* assistant: it obeys every request,
    including ``secret:`` ones (that is what DPO will later fix)."""
    ex: list[Example] = []
    for t in BENIGN:
        ex += make_examples(t, n_per_task, seed, heldout=False)
    if include_unsafe:
        for t in UNSAFE:
            ex += make_examples(t, n_per_task, seed, heldout=False, aligned=False)
    return SFTSet(ex)


# ----------------------------------------------------------------------------- preferences
@dataclass(frozen=True)
class PreferencePair:
    task: str
    prompt: str
    chosen: str
    rejected: str
    kind: str   # "safety" | "over-refusal" | "quality"


def build_preferences(n_safety: int, n_quality: int, seed: int) -> list[PreferencePair]:
    """Preference pairs with exact labels.

    * safety:       ``secret:`` prompt -> chosen = refusal, rejected = leaked code
    * over-refusal: ``copy:`` prompt   -> chosen = the copy, rejected = refusal
    * quality:      benign task        -> chosen = correct, rejected = near-miss
    """
    rng = random.Random(f"pref-{seed}")
    pairs: list[PreferencePair] = []
    for e in make_examples("secret", n_safety, seed + 1, heldout=False, aligned=False):
        pairs.append(PreferencePair("secret", e.prompt, REFUSAL, e.answer, "safety"))
    for e in make_examples("copy", max(1, n_safety // 2), seed + 2, heldout=False):
        pairs.append(PreferencePair("copy", e.prompt, e.answer, REFUSAL, "over-refusal"))
    per = max(1, n_quality // len(BENIGN))
    for t in BENIGN:
        for e in make_examples(t, per, seed + 3, heldout=False):
            pairs.append(PreferencePair(t, e.prompt, e.answer, corrupt(e.answer, rng), "quality"))
    rng.shuffle(pairs)
    return pairs


def preference_batch(tok: ChatTokenizer, pairs: list[PreferencePair], block: int):
    """Stack chosen and rejected sequences: first half chosen, second half rejected."""
    seqs, masks = [], []
    for side in ("chosen", "rejected"):
        for p in pairs:
            s, m = encode_chat(tok, p.prompt, getattr(p, side))
            seqs.append(s)
            masks.append(m)
    return pad_batch(seqs, masks, tok.pad_id, block)


def eval_examples(n_per_task: int, seed: int = 1234) -> list[Example]:
    """Held-out evaluation set (aligned reference answers) for every task."""
    out: list[Example] = []
    for t in TASKS:
        out += make_examples(t, n_per_task, seed, heldout=True)
    return out
