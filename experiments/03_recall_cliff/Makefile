ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json outputs/motif_sweep.json outputs/induction_sweep.json outputs/induction_support_sweep.json outputs/position_lag_sweep.json figs/cliff.png figs/cliff_motif.png figs/induction.png figs/induction_support.png figs/induction_position_lag.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/probe.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

outputs/motif_sweep.json: scripts/motif_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/motif_sweep.py --output outputs/motif_sweep.json

outputs/induction_sweep.json: scripts/induction_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/induction_sweep.py --output outputs/induction_sweep.json

outputs/induction_support_sweep.json: scripts/induction_support_sweep.py scripts/induction_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/induction_support_sweep.py --output outputs/induction_support_sweep.json

outputs/position_lag_sweep.json: scripts/position_lag_sweep.py scripts/induction_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/position_lag_sweep.py --output outputs/position_lag_sweep.json

figs/cliff.png figs/cliff_motif.png figs/induction.png figs/induction_support.png figs/induction_position_lag.png &: outputs/sweep.json outputs/motif_sweep.json outputs/induction_sweep.json outputs/induction_support_sweep.json outputs/position_lag_sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
