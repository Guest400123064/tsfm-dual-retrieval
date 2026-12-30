ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
L16 ?= ../00_copy_bands/outputs/forecasts.npz

.PHONY: all clean

FIGS = figs/nmse_conditions.png figs/charging.png

all: outputs/sweep.json outputs/forecasts.npz $(FIGS) outputs/frozen_stats.json outputs/frozen_forecasts.npz figs/frozen_stats.png

outputs/sweep.json outputs/forecasts.npz &: scripts/sweep.py $(L16) $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/probe.py
	$(PY) scripts/sweep.py --l16 $(L16) --output outputs/sweep.json

$(FIGS) &: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --output-dir figs

outputs/frozen_stats.json outputs/frozen_forecasts.npz &: scripts/frozen_stats.py scripts/sweep.py $(L16) outputs/forecasts.npz $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py
	$(PY) -u scripts/frozen_stats.py --l16 $(L16) --output outputs/frozen_stats.json

figs/frozen_stats.png: outputs/frozen_stats.json scripts/plot_frozen_stats.py $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_frozen_stats.py --input outputs/frozen_stats.json --output $@

clean:
	rm -rf outputs/* figs/*
