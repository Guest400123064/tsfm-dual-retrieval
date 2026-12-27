ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
GPU_PY ?= $(shell [ -x $(ROOT)/.venv-gpu/bin/python ] && echo $(ROOT)/.venv-gpu/bin/python || echo $(PY))
STEPS ?= 3000
BATCH ?= 128
SEEDS ?= 0 1 2

.PHONY: all data clean

all: outputs/sweep.json figs/real_world_and_gating.png figs/prefix_vs_dither.png outputs/real_clock_sweep.json figs/real_clock_validation.png outputs/nope_prefix_sweep.json

data:
	$(PY) scripts/fetch_data.py

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py
	$(PY) -u scripts/sweep.py --output outputs/sweep.json

figs/real_world_and_gating.png figs/prefix_vs_dither.png &: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/sweep.json --output-dir figs

outputs/real_clock_sweep.json: scripts/real_clock_sweep.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
	$(PY) -u scripts/real_clock_sweep.py --output outputs/real_clock_sweep.json

figs/real_clock_validation.png: outputs/real_clock_sweep.json scripts/plot_real_clock.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_real_clock.py --input outputs/real_clock_sweep.json --output figs/real_clock_validation.png

outputs/nope_prefix_sweep.json: scripts/nope_prefix_sweep.py $(ROOT)/src/retrieval/toy.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py
	$(GPU_PY) -u scripts/nope_prefix_sweep.py --steps $(STEPS) --batch $(BATCH) --seeds $(SEEDS) --output $@

clean:
	rm -rf outputs/* figs/*
