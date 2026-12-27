ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all smoke clean

all: outputs/sweep.json figs/cliff.png

smoke: outputs/smoke.json

outputs/smoke.json: scripts/smoke.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/smoke.py

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/probe.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

figs/cliff.png: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
