from typing import cast

import torch

from retrieval import model
from retrieval.model import Block

PATCH = 32


def test_shapes_and_patchify():
    for mixer in ("attn", "ssm"):
        m = model.build(mixer, num_layers=2)
        out = m(torch.randn(3, 4 * PATCH))
        assert out.shape == (3, 4, PATCH)


def test_attention_value_simplex_short_circuit():
    # Proposition 1 as a structural property: with identical patches, causal
    # attention is invariant to context length at every position, for any
    # weights. Under NoPE even the logits are position-invariant; under RoPE
    # the logits vary but the value simplex still collapses the output.
    for pos in ("none", "rope"):
        torch.manual_seed(0)
        m = model.build("attn", num_layers=2, pos=pos)
        patch = torch.randn(1, PATCH)
        outs = [m(patch.repeat(1, n)) for n in (1, 2, 4, 8)]
        reference = outs[0][0, -1]
        for out in outs[1:]:
            assert torch.allclose(out[0, -1], reference, atol=1e-5)
            assert torch.allclose(out[0], out[0, :1].expand_as(out[0]), atol=1e-5)


def test_ssm_charges_with_context_length():
    # The unnormalized recurrence must NOT be length-invariant: identical
    # inputs charge the state along a geometric series.
    torch.manual_seed(0)
    m = model.build("ssm", num_layers=2)
    patch = torch.randn(1, PATCH)
    outs = [m(patch.repeat(1, n))[0, -1] for n in (1, 2, 4)]
    assert not torch.allclose(outs[0], outs[1], atol=1e-3)
    assert not torch.allclose(outs[1], outs[2], atol=1e-3)


def test_gradients_flow_to_mixer_parameters():
    for mixer in ("attn", "ssm"):
        m = model.build(mixer)
        loss = m(torch.randn(2, 3 * PATCH)).square().mean()
        loss.backward()
        block = cast(Block, m.blocks[0]).mixer
        params = dict(block.named_parameters())
        if mixer == "attn":
            assert params["qkv.weight"].grad is not None
        else:
            assert params["theta"].grad is not None
            assert params["log_rho"].grad is not None


def test_alt_mixer_alternates():
    m = model.build("alt", num_layers=4)
    kinds = [type(m.blocks[i].mixer).__name__ for i in range(4)]
    assert kinds == [
        "CausalAttention",
        "ComplexLinearSSM",
        "CausalAttention",
        "ComplexLinearSSM",
    ]
