ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all data clean

all: outputs/synthetic.json outputs/ecg.json

data:
	$(PY) scripts/fetch_data.py

outputs/synthetic.json: scripts/synthetic.py $(ROOT)/src/retrieval/alignment.py $(ROOT)/src/retrieval/backends.py
	$(PY) scripts/synthetic.py --output outputs/synthetic.json

outputs/ecg.json: scripts/ecg.py $(ROOT)/src/retrieval/alignment.py $(ROOT)/src/retrieval/backends.py | data
	$(PY) scripts/ecg.py --output outputs/ecg.json

clean:
	rm -rf outputs/*
