ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json figs/circle_map_ceiling.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py
	$(PY) -u scripts/sweep.py --output outputs/sweep.json

figs/circle_map_ceiling.png: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/sweep.json --output $@

clean:
	rm -rf outputs/* figs/*
