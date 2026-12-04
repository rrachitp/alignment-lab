"""Character-level tokenizer with chat special tokens.

The vocabulary is fixed (printable ASCII + a few special tokens), so every
stage of the pipeline - pre-training, SFT, DPO, quantisation - shares the same
token ids and checkpoints stay interchangeable.

Chat template (one turn)::

    <|user|>reverse: abc<|assistant|>cba<|eos|>
"""
from __future__ import annotations

import string

PAD, BOS, EOS, USER, ASSISTANT = "<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"
SPECIALS = [PAD, BOS, EOS, USER, ASSISTANT]
CHARS = list(string.ascii_lowercase + string.ascii_uppercase + string.digits + " .,:;!?'+-=*/()\n")


class ChatTokenizer:
    kind = "chat-char"

    def __init__(self, chars: list[str] | None = None):
        self.chars = list(chars or CHARS)
        self.itos = SPECIALS + self.chars
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.unk = self.stoi["?"]

    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    def encode(self, text: str) -> list[int]:
        """Encode text; special tokens written literally (``<|eos|>``) become single ids."""
        out: list[int] = []
        i = 0
        while i < len(text):
            if text[i] == "<":
                for sp in SPECIALS:
                    if text.startswith(sp, i):
                        out.append(self.stoi[sp])
                        i += len(sp)
                        break
                else:
                    out.append(self.unk)
                    i += 1
                continue
            out.append(self.stoi.get(text[i], self.unk))
            i += 1
        return out

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            if not 0 <= i < len(self.itos):
                continue
            t = self.itos[i]
            if skip_special and t in SPECIALS:
                continue
            parts.append(t)
        return "".join(parts)

    # ------------------------------------------------------------------
    def prompt(self, user: str) -> str:
        return f"{BOS}{USER}{user}{ASSISTANT}"

    def chat(self, user: str, assistant: str) -> str:
        return f"{self.prompt(user)}{assistant}{EOS}"

    def to_dict(self) -> dict:
        return {"type": self.kind, "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> ChatTokenizer:
        return cls(d.get("chars"))
