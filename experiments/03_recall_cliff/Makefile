ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json outputs/motif_sweep.json figs/cliff.png figs/cliff_motif.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/data.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

outputs/motif_sweep.json: scripts/motif_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/motif_sweep.py --output outputs/motif_sweep.json

figs/cliff.png figs/cliff_motif.png &: outputs/sweep.json outputs/motif_sweep.json scripts/plot.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
