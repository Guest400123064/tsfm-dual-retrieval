ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json figs/cliff.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/data.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

figs/cliff.png: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
