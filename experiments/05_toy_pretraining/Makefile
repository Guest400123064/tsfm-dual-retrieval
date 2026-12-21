ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/smoke.json

outputs/smoke.json: scripts/smoke.py $(ROOT)/src/retrieval/model.py $(ROOT)/src/retrieval/data.py
	$(PY) scripts/smoke.py --output outputs/smoke.json

clean:
	rm -rf outputs/* figs/*
