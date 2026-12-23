import numpy as np
import pytest
import torch

from retrieval.toy import (
    MIXERS,
    NOTCH7,
    ToyForecaster,
    sample_mixed_batch,
    sample_patch_normalized_motif_cycles,
)


def test_prop1_exact_invariance_vs_symmetry_breaking():
    """Bare 2L-RoPE satisfies Prop. 1 identically; all other 4 mixers break it."""
    torch.manual_seed(0)
    patch = torch.randn(2, 32)
    x_rep = patch.repeat(1, 8)

    m_rope = ToyForecaster("rope").eval()
    with torch.no_grad():
        out_rope = m_rope(x_rep)
    torch.testing.assert_close(
        out_rope, out_rope[:, :1].expand_as(out_rope), atol=1e-5, rtol=1e-5
    )
    m_nope = ToyForecaster("rope", use_rope=False).eval()
    m_nope.load_state_dict(m_rope.state_dict())
    with torch.no_grad():
        out_nope = m_nope(x_rep)
        x_vary = torch.randn(2, 128)
        assert not torch.allclose(m_rope(x_vary), m_nope(x_vary))
    torch.testing.assert_close(
        out_nope, out_nope[:, :1].expand_as(out_nope), atol=1e-5, rtol=1e-5
    )
    assert sum(p.numel() for p in m_nope.parameters()) == sum(
        p.numel() for p in m_rope.parameters()
    )

    for mixer in ("ssm", "rope_bos", "hybrid", "hybrid_bos"):
        torch.manual_seed(0)
        m = ToyForecaster(mixer).eval()
        with torch.no_grad():
            out = m(x_rep)
        diff = float((out[:, -1] - out[:, 0]).abs().max())
        assert diff > 1e-4, f"{mixer} failed to break L=1 symmetry (diff={diff})"


def test_mixers_are_parameter_matched():
    counts = {
        m: sum(p.numel() for p in ToyForecaster(m, hidden_size=128).parameters())
        for m in MIXERS
    }
    base = counts["rope"]
    for m, n_params in counts.items():
        rel_diff = abs(n_params - base) / base
        assert rel_diff < 0.01, f"{m} param count {n_params} differs from rope {base}"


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


def test_sample_motif_cycles_per_patch_norm_and_no_fixed_lag_shortcut():
    rng = np.random.default_rng(0)
    seq = sample_patch_normalized_motif_cycles(
        rng, n_rows=64, k_values=(3, 5, 7), n_patches=16
    )
    patches = seq.reshape(64, 17, 32)
    # Every individual 32-sample patch is zero-mean unit-RMS.
    np.testing.assert_allclose(patches.mean(axis=-1), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.sqrt((patches**2).mean(axis=-1)), 1.0, atol=1e-6)
    # Target patch (idx 16) is NOT always equal to patch 0 (since K in {3,5,7}
    # does not divide 16).
    eq_patch0 = np.all(np.isclose(patches[:, 16], patches[:, 0], atol=1e-5), axis=-1)
    assert not eq_patch0.any()


def test_sample_mixed_batch_shapes():
    rng = np.random.default_rng(0)
    x, y = sample_mixed_batch(rng, 64, n_patches=16, notches=[NOTCH7], noise_std=0.2)
    assert x.shape == (64, 512)
    assert y.shape == (64, 512)
    assert x.dtype == np.float32 and y.dtype == np.float32
