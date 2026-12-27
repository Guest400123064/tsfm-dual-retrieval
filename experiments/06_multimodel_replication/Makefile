ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json figs/multimodel_dissociation.png figs/timesfm3_basin_dither.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py $(ROOT)/src/retrieval/probe.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

figs/multimodel_dissociation.png figs/timesfm3_basin_dither.png &: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/sweep.json --output-dir figs

clean:
	rm -rf outputs/* figs/*
