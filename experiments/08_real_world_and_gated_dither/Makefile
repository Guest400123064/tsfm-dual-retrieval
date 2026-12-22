ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all data clean

all: outputs/sweep.json figs/real_world_and_gating.png figs/prefix_vs_dither.png

data:
	$(PY) scripts/fetch_data.py

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/data.py
	$(PY) -u scripts/sweep.py --output outputs/sweep.json

figs/real_world_and_gating.png figs/prefix_vs_dither.png &: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/sweep.json --output-dir figs

clean:
	rm -rf outputs/* figs/*
