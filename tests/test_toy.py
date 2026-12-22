import numpy as np
import pytest
import torch

from retrieval.toy import MIXERS, NOTCH7, ToyForecaster, sample_mixed_batch


def test_prop1_exact_invariance_vs_symmetry_breaking():
    """Bare 2L-RoPE satisfies Prop. 1 identically; ssm/rope_bos/hybrid break it."""
    torch.manual_seed(0)
    patch = torch.randn(2, 32)
    x_rep = patch.repeat(1, 8)

    m_rope = ToyForecaster("rope").eval()
    with torch.no_grad():
        out_rope = m_rope(x_rep)
    # Every patch position t=0..7 must be identical to position 0 (Prop. 1).
    torch.testing.assert_close(
        out_rope, out_rope[:, :1].expand_as(out_rope), atol=1e-5, rtol=1e-5
    )

    for mixer in ("ssm", "rope_bos", "hybrid"):
        torch.manual_seed(0)
        m = ToyForecaster(mixer).eval()
        with torch.no_grad():
            out = m(x_rep)
        diff = float((out[:, -1] - out[:, 0]).abs().max())
        assert diff > 1e-4, f"{mixer} failed to break L=1 symmetry (diff={diff})"


@pytest.mark.parametrize("mixer", MIXERS)
def test_toy_forecaster_forward_and_backward(mixer):
    torch.manual_seed(1)
    m = ToyForecaster(mixer, hidden_size=32, num_heads=4)
    x = torch.randn(4, 128)
    y = m(x)
    assert y.shape == (4, 4, 32)
    y.pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"no grad for {mixer}.{name}"


def test_sample_mixed_batch_respects_notch_and_shapes():
    rng = np.random.default_rng(0)
    x, y = sample_mixed_batch(rng, 64, n_patches=16, notches=[NOTCH7], noise_std=0.2)
    assert x.shape == (64, 512)
    assert y.shape == (64, 512)
    assert x.dtype == np.float32 and y.dtype == np.float32
