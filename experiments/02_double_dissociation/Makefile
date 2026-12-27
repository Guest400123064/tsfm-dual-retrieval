ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

FIGS = figs/dissociation.png figs/examples.png figs/controls.png

all: outputs/sweep.json outputs/forecasts.npz outputs/controls.json $(FIGS)

outputs/sweep.json outputs/forecasts.npz &: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

outputs/controls.json: scripts/controls.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/controls.py --output outputs/controls.json

$(FIGS) &: outputs/sweep.json outputs/forecasts.npz outputs/controls.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/motifs.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
