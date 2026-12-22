"""Fetch real-world quasi-periodic data: MIT-BIH sinus ECG + NAB event streams."""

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
        print(
            f"MIT-BIH {name}: fs={record.fs}Hz {len(ann.sample)} beats, "
            f"median RR={np.median(rr):.0f} samples"
        )


def fetch_nab() -> None:
    out = DATA / "nab"
    out.mkdir(parents=True, exist_ok=True)
    for rel in NAB_FILES:
        target = out / Path(rel).name
        if not target.exists():
            urllib.request.urlretrieve(f"{NAB_BASE}/{rel}", target)
        n_rows = len(target.read_text().splitlines()) - 1
        print(f"NAB {target.name}: {n_rows} rows")


if __name__ == "__main__":
    fetch_ecg()
    fetch_nab()
    sys.exit(0)
