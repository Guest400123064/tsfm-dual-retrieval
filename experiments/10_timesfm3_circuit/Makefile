ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

.PHONY: all clean

all: outputs/sweep.json figs/circuit_evidence.png outputs/path_sweep.json figs/path_evidence.png outputs/position_readout_controls.json figs/position_readout_controls.png outputs/remediation_offset.json figs/remediation_offset.png outputs/geometry_sweep.json figs/geometry_depth.png figs/geometry_position.png figs/geometry_time_position_deviation.png figs/geometry_time_shared_step.png figs/geometry_time_shared_state.png figs/geometry_time_effective_rank.png

outputs/sweep.json: scripts/sweep.py $(ROOT)/src/retrieval/timesfm3_circuit.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/motifs.py
	$(PY) -u scripts/sweep.py --output $@

figs/circuit_evidence.png: outputs/sweep.json scripts/plot.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot.py --input outputs/sweep.json --output $@

outputs/path_sweep.json: scripts/path_sweep.py scripts/sweep.py $(ROOT)/src/retrieval/timesfm3_circuit.py $(ROOT)/src/retrieval/backends.py
	$(PY) -u scripts/path_sweep.py --output $@

figs/path_evidence.png: outputs/path_sweep.json scripts/plot_path.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_path.py --input outputs/path_sweep.json --output $@

outputs/position_readout_controls.json: scripts/position_readout.py scripts/sweep.py $(ROOT)/src/retrieval/timesfm3_circuit.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/motifs.py
	$(PY) -u scripts/position_readout.py --output $@

figs/position_readout_controls.png: outputs/position_readout_controls.json scripts/plot_position_readout.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_position_readout.py --input outputs/position_readout_controls.json --output $@

outputs/remediation_offset.json: scripts/remediation_offset.py scripts/sweep.py $(ROOT)/src/retrieval/timesfm3_circuit.py $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/motifs.py
	$(PY) -u scripts/remediation_offset.py --output $@

figs/remediation_offset.png: outputs/remediation_offset.json scripts/plot_remediation_offset.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_remediation_offset.py --input outputs/remediation_offset.json --output $@

outputs/geometry_sweep.json: scripts/geometry_sweep.py scripts/sweep.py $(ROOT)/src/retrieval/timesfm3_circuit.py $(ROOT)/src/retrieval/geometry.py $(ROOT)/src/retrieval/backends.py
	$(PY) -u scripts/geometry_sweep.py --output $@

figs/geometry_depth.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_geometry.py --input outputs/geometry_sweep.json --output $@

figs/geometry_position.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_geometry.py --positions --input outputs/geometry_sweep.json --output $@

figs/geometry_time_%.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(ROOT)/src/retrieval/plotting.py
	$(PY) scripts/plot_geometry.py --layer-time $* --input outputs/geometry_sweep.json --output $@

clean:
	rm -rf outputs/* figs/*
