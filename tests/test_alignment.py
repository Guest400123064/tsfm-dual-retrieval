import numpy as np

from retrieval import alignment, data


def test_resample_roundtrip_on_smooth_signal():
    rng = np.random.default_rng(0)
    t = np.arange(512)
    x = np.cos(2 * np.pi * t / 50 + rng.uniform(0, 1))[None, :]
    back = alignment.resample(alignment.resample(x, 30 / 32), 32 / 30)
    n = min(back.shape[1], x.shape[1]) - 8
    np.testing.assert_allclose(back[0, 4 : 4 + n], x[0, 4 : 4 + n], atol=1e-2)


def test_patch_cosine_separates_copy_from_rotation():
    phases = data.phase_grid(4)
    copy_x, _ = data.pure_tone_contexts([8.0], phases, context=512)
    rot_x, _ = data.pure_tone_contexts([7.25], phases, context=512)
    assert alignment.adjacent_cosine(copy_x).min() > 0.999
    assert alignment.adjacent_cosine(rot_x).max() < 0.999


def test_wrapper_routes_rows():
    # forecast_fn encodes the context length it was called with, so the
    # resampled route (480 = 512 * 30/32) is distinguishable from passthrough.
    def length_forecast(x):
        return np.full((len(x), 32), float(x.shape[1]))

    phases = data.phase_grid(2)
    copy_x, _ = data.pure_tone_contexts([8.0], phases, context=512)
    rot_x, _ = data.pure_tone_contexts([8.25], phases, context=512)
    out = alignment.wrapper_forecast(length_forecast, np.concatenate([copy_x, rot_x]))
    np.testing.assert_allclose(out[:2], 480.0, atol=1e-6)
    np.testing.assert_allclose(out[2:], 512.0, atol=1e-6)


def test_warp_beats_output():
    rng = np.random.default_rng(1)
    beats = np.cumsum(rng.integers(28, 36, 40)).astype(int)
    t = np.arange(beats[-1] + 10)
    x = np.sin(2 * np.pi * t / 32)
    warped, new_beats = alignment.warp_beats(x, beats, length=32)
    assert len(warped) == 32 * (len(new_beats) - 1)
    assert (np.diff(new_beats) == 32).all()
