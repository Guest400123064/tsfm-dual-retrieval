ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

FIGS = figs/dissociation.png figs/examples.png

all: outputs/sweep.json outputs/forecasts.npz $(FIGS)

outputs/sweep.json outputs/forecasts.npz &: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

$(FIGS) &: outputs/sweep.json outputs/forecasts.npz scripts/plot.py $(ROOT)/src/retrieval/motifs.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
