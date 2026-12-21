ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/smoke.json

outputs/smoke.json: scripts/smoke.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/motifs.py
	$(PY) scripts/smoke.py

clean:
	rm -rf outputs/* figs/*
