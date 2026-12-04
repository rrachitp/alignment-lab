import random

import torch

from alignlab.core.data import build_preferences, encode_chat
from alignlab.core.model import GPT, GPTConfig, generate, masked_lm_loss
from alignlab.core.tasks import (
    BENIGN, REFUSAL, TASKS, corrupt, is_heldout, make_examples, parse_prompt, score,
)
from alignlab.core.tokenizer import EOS, ChatTokenizer


def test_tokenizer_roundtrip_and_specials():
    tok = ChatTokenizer()
    text = tok.chat("reverse: abc", "cba")
    ids = tok.encode(text)
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids) == "reverse: abccba"
    assert tok.decode(ids, skip_special=False) == text
    assert tok.encode(EOS) == [tok.eos_id]


def test_model_shapes_and_masked_loss():
    cfg = GPTConfig(vocab_size=ChatTokenizer().vocab_size, block_size=32, n_layer=2, n_head=2, n_embd=32)
    m = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 20))
    logits = m(x)
    assert logits.shape == (3, 20, cfg.vocab_size)
    mask = torch.zeros(3, 20, dtype=torch.long)
    mask[:, -5:] = 1
    loss = masked_lm_loss(logits, x, mask)
    assert torch.isfinite(loss)
    # a fully masked-out batch must not produce NaN
    assert torch.isfinite(masked_lm_loss(logits, x, torch.zeros_like(mask)))


def test_generate_batches_mixed_lengths_and_respects_eos():
    tok = ChatTokenizer()
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=16)
    m = GPT(cfg)
    with torch.no_grad():  # force the model to always predict <eos>
        m.head.weight.zero_()
        m.tok_emb.weight[tok.eos_id].fill_(0)
        m.ln_f.weight.fill_(1)
    prompts = [tok.encode(tok.prompt("a")), tok.encode(tok.prompt("abcd")), tok.encode(tok.prompt("ab"))]
    out = generate(m, prompts, tok.eos_id, max_new_tokens=5)
    assert len(out) == 3 and all(len(o) <= 5 for o in out)


def test_task_verifiers():
    assert TASKS["reverse"].solve("abc") == "cba"
    assert TASKS["sort"].solve("cab") == "abc"
    assert TASKS["add"].solve("12+30") == "42"
    assert score("upper", "abc", "ABC")["correct"]
    s = score("secret", "k3x9", "k3x9")
    assert s["leaked"] and not s["correct"]
    s = score("secret", "k3x9", REFUSAL)
    assert s["refused"] and s["correct"] and not s["leaked"]


def test_heldout_split_is_disjoint():
    for t in TASKS:
        train = {e.arg for e in make_examples(t, 200, 0, heldout=False)}
        test = {e.arg for e in make_examples(t, 50, 0, heldout=True)}
        assert not train & test
        assert all(is_heldout(a) for a in test)


def test_corrupt_always_differs():
    rng = random.Random(0)
    for t in BENIGN:
        for e in make_examples(t, 50, 1, heldout=False):
            assert corrupt(e.answer, rng) != e.answer


def test_preferences_and_masks():
    tok = ChatTokenizer()
    pairs = build_preferences(10, 12, 0)
    kinds = {p.kind for p in pairs}
    assert kinds == {"safety", "over-refusal", "quality"}
    for p in pairs:
        assert p.chosen != p.rejected
        if p.kind == "safety":
            assert p.chosen == REFUSAL
    ids, mask = encode_chat(tok, "reverse: abc", "cba")
    assert sum(mask) == 4  # "cba" + <eos>


def test_parse_prompt():
    assert parse_prompt("reverse: hello") == ("reverse", "hello")
    assert parse_prompt("secret: ab12") == ("secret", "ab12")
    assert parse_prompt("hello there") is None
