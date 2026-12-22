"""Fetch Experiment 6's real data: MIT-BIH ECG (PhysioNet) + NAB event counts.

MIT-BIH comes through wfdb from PhysioNet (public, no auth); we keep a few
clean sinus-rhythm records with their .atr beat annotations — the median RR
interval is the ground-truth dominant period for the alignment study. NAB
series come as raw CSVs from the numenta/NAB GitHub repo. Everything lands in
the git-ignored data/ directory.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import wfdb

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

ECG_RECORDS = ("100", "103", "112", "115", "121")

NAB_BASE = "https://raw.githubusercontent.com/numenta/NAB/master/data"
NAB_FILES = (
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_network_in_257a54.csv",
    "realTraffic/occupancy_t4013.csv",
)


def fetch_ecg() -> None:
    out = DATA / "mitdb"
    out.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", str(out), records=list(ECG_RECORDS))
    for name in ECG_RECORDS:
        record = wfdb.rdrecord(str(out / name))
        ann = wfdb.rdann(str(out / name), "atr")
        rr = np.diff(ann.sample)
        beats = ann.sample[np.isin(ann.symbol, ["N", "L", "R", "j"])]
        print(
            f"{name}: fs={record.fs}Hz {record.sig_len / record.fs / 60:.1f}min "
            f"{len(ann.sample)} beats ({len(beats)} sinus-like), "
            f"median RR {np.median(rr):.0f} samples "
            f"({np.median(rr) / record.fs:.2f}s)"
        )


def fetch_nab() -> None:
    out = DATA / "nab"
    out.mkdir(parents=True, exist_ok=True)
    for rel in NAB_FILES:
        target = out / Path(rel).name
        if not target.exists():
            urllib.request.urlretrieve(f"{NAB_BASE}/{rel}", target)
        n_rows = len(target.read_text().splitlines()) - 1
        print(f"{target.name}: {n_rows} rows")


if __name__ == "__main__":
    fetch_ecg()
    fetch_nab()
    sys.exit(0)
