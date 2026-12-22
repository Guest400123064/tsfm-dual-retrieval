ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
ARMS ?= notch7 notch8
MIXERS ?= attn ssm alt
SEEDS ?= 0

.PHONY: all smoke pretrain evaluate clean

all: smoke pretrain evaluate

smoke: outputs/smoke.json

outputs/smoke.json: scripts/smoke.py $(ROOT)/src/retrieval/model.py $(ROOT)/src/retrieval/data.py
	$(PY) scripts/smoke.py --output outputs/smoke.json

pretrain: scripts/pretrain.py $(ROOT)/src/retrieval/model.py $(ROOT)/src/retrieval/corpus.py $(ROOT)/src/retrieval/data.py
	for arm in $(ARMS); do \
	  for mixer in $(MIXERS); do \
	    for seed in $(SEEDS); do \
	      $(PY) scripts/pretrain.py --arm $$arm --mixer $$mixer --seed $$seed; \
	    done; \
	  done; \
	done

evaluate: pretrain scripts/evaluate.py
	for arm in $(ARMS); do \
	  $(PY) scripts/evaluate.py --arm $$arm \
	    --mixers $$(echo $(MIXERS) | tr ' ' ',') \
	    --seeds $$(echo $(SEEDS) | tr ' ' ','); \
	done

clean:
	rm -rf outputs/* figs/*
