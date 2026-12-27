ROOT ?= ../..
# Dedicated CUDA-12 venv with sm_61-compatible PyTorch for local GTX 1070;
# falls back to the main venv if .venv-gpu is absent.
PY ?= $(shell [ -x $(ROOT)/.venv-gpu/bin/python ] && echo $(ROOT)/.venv-gpu/bin/python || echo $(ROOT)/.venv/bin/python)
STEPS ?= 3000
BATCH ?= 128
SEEDS ?= 0 1 2

.PHONY: all clean

all: outputs/results.json figs/controlled_pretraining.png

outputs/results.json: scripts/train_eval.py $(ROOT)/src/retrieval/toy.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py
	$(PY) -u scripts/train_eval.py --steps $(STEPS) --batch $(BATCH) --seeds $(SEEDS) --output outputs/results.json

figs/controlled_pretraining.png: outputs/results.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/results.json --output $@

clean:
	rm -rf outputs/* figs/*
