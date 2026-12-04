import copy
import math

import pytest
import torch

from alignlab.core.data import build_preferences, preference_batch
from alignlab.core.lora import adapters_disabled, inject_lora, lora_layers, merge_lora, trainable_params
from alignlab.core.model import GPT, GPTConfig, sequence_logprobs
from alignlab.core.quant import QuantLinear, _pack_int4, _unpack_int4, model_bytes, quantize_model
from alignlab.core.tokenizer import ChatTokenizer
from alignlab.core.train import OptimConfig, dpo, dpo_loss


def _model(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=ChatTokenizer().vocab_size, block_size=48, n_layer=2, n_head=2, n_embd=32)).eval()


def test_lora_starts_identical_and_merges_exactly():
    m = _model()
    x = torch.randint(0, m.cfg.vocab_size, (2, 12))
    before = m(x)
    wrapped = inject_lora(m, r=4, alpha=8)
    assert len(wrapped) == 2 * 4
    assert torch.allclose(m(x), before, atol=1e-6)  # B = 0 at init
    for layer in lora_layers(m):
        torch.nn.init.normal_(layer.lora_B, std=0.05)
    adapted = m(x)
    assert not torch.allclose(adapted, before)
    with adapters_disabled(m):
        assert torch.allclose(m(x), before, atol=1e-6)
    train, total = trainable_params(m)
    assert 0 < train < total * 0.5
    merge_lora(m)
    assert not lora_layers(m)
    assert torch.allclose(m(x), adapted, atol=1e-5)


def test_dpo_loss_properties():
    z = torch.zeros(4)
    loss, stats = dpo_loss(z, z, z, z, beta=0.1)
    assert math.isclose(float(loss), math.log(2), rel_tol=1e-6)
    good, _ = dpo_loss(torch.full((4,), 2.0), torch.full((4,), -2.0), z, z, beta=0.5)
    assert float(good) < math.log(2)


def test_dpo_training_raises_preference_accuracy():
    tok = ChatTokenizer()
    m = _model(1)
    pairs = build_preferences(16, 14, 0)
    ids, mask = preference_batch(tok, pairs, m.cfg.block_size)
    n = len(pairs)

    def margin(model):
        with torch.no_grad():
            lp = sequence_logprobs(model, ids, mask)
        return float((lp[:n] - lp[n:]).mean())

    before = margin(m)
    res = dpo(m, pairs, tok, OptimConfig(steps=40, batch_size=16, lr=5e-3, warmup=2, log_every=10), beta=0.5)
    assert res["trainable_params"] < res["total_params"]
    assert margin(m) > before


def test_int4_pack_roundtrip():
    q = torch.randint(-8, 8, (101,), dtype=torch.int8)
    assert torch.equal(_unpack_int4(_pack_int4(q), q.numel()), q)


@pytest.mark.parametrize("bits,tol", [(8, 0.02), (4, 0.2)])
def test_quant_linear_error_and_size(bits, tol):
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 48, bias=False)
    ql = QuantLinear(lin, bits=bits, group_size=32)
    rel = (ql.dequantize() - lin.weight).norm() / lin.weight.norm()
    assert rel < tol
    assert ql.storage_bytes() < lin.weight.numel() * 4 / (3.5 if bits == 8 else 6)
    x = torch.randn(5, 64)
    assert torch.allclose(ql(x), lin(x), atol=0.15 if bits == 4 else 0.02)


def test_quantize_model_report():
    m = _model()
    q, rep = quantize_model(m, bits=4)
    assert rep.quant_bytes == model_bytes(q) < rep.fp32_bytes
    assert rep.compression > 1.5
    assert set(rep.layer_errors) == {f"blocks.{i}.{n}" for i in range(2)
                                     for n in ("attn.qkv", "attn.proj", "mlp.fc", "mlp.proj")}
    x = torch.randint(0, m.cfg.vocab_size, (2, 10))
    assert torch.isfinite(q(x)).all()
    assert copy.deepcopy(q) is not None
