import runpy
from pathlib import Path

import numpy as np


def test_raw_clock_matches_global_cycle_duration():
    path = (
        Path(__file__).parent.parent
        / "experiments/08_real_world_and_gated_dither/scripts/real_clock_sweep.py"
    )
    make_grid = runpy.run_path(str(path))["_make_grid"]
    windows = [("100", np.arange(8000, dtype=float), 300.0, 360.0)]

    raw_x, raw_y, raw = make_grid(windows, None)
    global_x, global_y, global_grid = make_grid(windows, 32)

    assert raw_x.shape == (1, 4800)
    assert raw_y.shape == (1, 300)
    assert (raw["context"], raw["horizon"]) == (4800, 300)
    assert global_x.shape == (1, 512)
    assert global_y.shape == (1, 32)
    assert (global_grid["context"], global_grid["horizon"]) == (512, 32)
