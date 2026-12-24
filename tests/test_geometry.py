import numpy as np

from retrieval.geometry import trajectory_metrics


def test_constant_states_have_no_position_or_step_geometry():
    metrics = trajectory_metrics(np.ones((3, 4, 8)))
    np.testing.assert_allclose(metrics["position_deviation"], 0)
    np.testing.assert_allclose(metrics["shared_step"], 0)
    np.testing.assert_allclose(metrics["shared_state"], 1)
    np.testing.assert_allclose(metrics["effective_rank"], 0)


def test_common_linear_trajectory_is_shared_and_one_dimensional():
    offsets = np.arange(4)[:, None, None]
    positions = np.arange(3)[None, :, None]
    direction = np.arange(1, 9)[None, None, :]
    metrics = trajectory_metrics((offsets + positions) * direction)
    np.testing.assert_allclose(metrics["shared_step"][1:], 1)
    np.testing.assert_allclose(metrics["step_coherence"][2:], 1)
    np.testing.assert_allclose(metrics["effective_rank"], 1)
