ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

FIGS = figs/nmse.png figs/examples.png

all: outputs/sweep.json outputs/forecasts.npz $(FIGS)

outputs/sweep.json outputs/forecasts.npz &: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

$(FIGS) &: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
