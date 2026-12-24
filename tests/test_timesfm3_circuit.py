import numpy as np
import torch

from retrieval.timesfm3_circuit import (
    attention_scores,
    duplicate_sources,
    edit_head_input,
    rms_norm_linear_contributions,
    successor_sources,
    token_slice,
    zero_prefix_normalized_gain,
)


def test_zero_prefix_gain_matches_running_variance_dilution():
    gain = zero_prefix_normalized_gain(4)
    np.testing.assert_allclose(gain**2, [2.0, 1.5, 4.0 / 3.0, 1.25])


def test_rms_norm_linear_contributions_sum_to_projection():
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(2, 3, 4, generator=generator)
    linear = torch.nn.Linear(4, 5, bias=False)
    norm = torch.nn.RMSNorm(5)
    readout = torch.randn(3, 5, generator=generator)
    raw = linear(x)
    actual = np.einsum("bto,to->bt", norm(raw).detach().numpy(), readout.numpy())
    contributions = rms_norm_linear_contributions(
        x.numpy(),
        raw.detach().numpy(),
        linear.weight.detach().numpy(),
        norm.weight.detach().numpy(),
        readout.numpy(),
        norm.eps,
    )
    np.testing.assert_allclose(contributions.sum(axis=-1), actual, atol=2e-6, rtol=1e-5)


def test_cycle_successor_and_duplicate_offsets():
    assert successor_sources(15, 4) == [4, 8, 12]
    assert duplicate_sources(15, 4) == [3, 7, 11]
    assert successor_sources(3, 4) == []
    assert duplicate_sources(3, 4) == []


def test_forecast_successor_uses_final_input_patch():
    attention = np.zeros((1, 1, 1, 18, 18))
    attention[0, 0, 0, 16, [4, 8, 12]] = 0.2
    attention[0, 0, 0, 16, 15] = 0.4
    scores = attention_scores(attention, length=16, period=4)
    np.testing.assert_approx_equal(scores["forecast_successor"][0, 0], 0.6)
    assert scores["forecast_duplicate"][0, 0] == 0.0
    assert scores["forecast_previous"][0, 0] == 0.4


def test_zero_ablation_changes_only_requested_head():
    x = torch.arange(2 * 5 * 8, dtype=torch.float32).view(2, 5, 8)
    out = edit_head_input(x, head=1, head_dim=4, ablate=True)
    assert torch.equal(out.view(2, 5, 2, 4)[:, :, 0], x.view(2, 5, 2, 4)[:, :, 0])
    assert torch.count_nonzero(out.view(2, 5, 2, 4)[:, :, 1]) == 0
    assert torch.equal(x.view(2, 5, 2, 4)[:, :, 1], out.view(2, 5, 2, 4)[:, :, 0] + 4)


def test_suffix_patch_aligns_different_sequence_lengths():
    x = torch.zeros(2, 6, 8)
    source = torch.arange(2 * 9 * 4, dtype=torch.float32).view(2, 9, 4)
    out = edit_head_input(x, head=1, head_dim=4, source=source, suffix=3)
    view = out.view(2, 6, 2, 4)
    assert torch.count_nonzero(view[:, :-3]) == 0
    assert torch.equal(view[:, -3:, 1], source[:, -3:])
    assert torch.count_nonzero(view[:, :, 0]) == 0


def test_patch_rejects_mismatched_batch_or_head_dim():
    x = torch.zeros(2, 6, 8)
    with np.testing.assert_raises(ValueError):
        edit_head_input(x, 1, 4, source=torch.zeros(1, 9, 4))
    with np.testing.assert_raises(ValueError):
        edit_head_input(x, 1, 4, source=torch.zeros(2, 9, 8))


def test_last_input_patch_aligns_prefix_shifted_positions():
    x = torch.zeros(2, 6, 8)
    source = torch.arange(2 * 9 * 4, dtype=torch.float32).view(2, 9, 4)
    out = edit_head_input(x, 1, 4, source=source, region="last_input", context=4)
    view = out.view(2, 6, 2, 4)
    assert torch.count_nonzero(view[:, :3]) == 0
    assert torch.count_nonzero(view[:, 4:]) == 0
    assert torch.equal(view[:, 3, 1], source[:, 6])


def test_forecast_patch_and_position_ablation_are_distinct():
    assert token_slice(18, 16, "last_input") == slice(15, 16)
    assert token_slice(18, 16, "context") == slice(0, 16)
    assert token_slice(18, 16, "forecast") == slice(16, None)
    assert token_slice(18, 16, "input:3") == slice(3, 4)
    with np.testing.assert_raises(ValueError):
        token_slice(18, 16, "input:16")
    x = torch.ones(2, 18, 8)
    out = edit_head_input(x, 0, 4, ablate=True, ablate_region="last_input", context=16)
    view = out.view(2, 18, 2, 4)
    assert torch.count_nonzero(view[:, 15, 0]) == 0
    assert torch.count_nonzero(view[:, 14, 0]) == 8
    assert torch.count_nonzero(view[:, 16, 0]) == 8
