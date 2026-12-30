ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python

MODEL_DEPS = $(ROOT)/src/retrieval/backends.py $(ROOT)/src/retrieval/checkpoint.py $(ROOT)/src/retrieval/io.py
CASE_DEPS = scripts/sweep.py $(MODEL_DEPS) $(ROOT)/src/retrieval/data.py $(ROOT)/src/retrieval/dither.py $(ROOT)/src/retrieval/metrics.py $(ROOT)/src/retrieval/motifs.py
SWEEP_DEPS = $(CASE_DEPS) $(ROOT)/src/retrieval/timesfm3_circuit.py
PLOT_DEPS = $(ROOT)/src/retrieval/io.py $(ROOT)/src/retrieval/plotting.py

.PHONY: all clean

all: outputs/sweep.json figs/circuit_evidence.png outputs/path_sweep.json figs/path_evidence.png outputs/position_readout_controls.json figs/position_readout_controls.png outputs/remediation_offset.json figs/remediation_offset.png outputs/cross_time_direction.json figs/cross_time_direction.png outputs/global_direction_generalization.json figs/global_direction_generalization.png outputs/readout_nullspace.json figs/readout_nullspace.png outputs/cross_a_routing.json figs/cross_a_routing.png outputs/routing_mediation.json figs/routing_mediation.png outputs/rectifier_attribution.json figs/rectifier_attribution.png outputs/timestral_common_direction.json figs/timestral_common_direction.png outputs/timestral_circuit_attribution.json figs/timestral_circuit_attribution.png outputs/timestral_boundary_screen.json figs/timestral_boundary_screen.png outputs/timestral_neuron_interventions.json figs/timestral_neuron_interventions.png outputs/geometry_sweep.json figs/geometry_depth.png figs/geometry_position.png figs/geometry_time_position_deviation.png figs/geometry_time_shared_step.png figs/geometry_time_shared_state.png figs/geometry_time_effective_rank.png

outputs/sweep.json: $(SWEEP_DEPS)
	$(PY) -u scripts/sweep.py --output $@

figs/circuit_evidence.png: outputs/sweep.json scripts/plot.py $(PLOT_DEPS)
	$(PY) scripts/plot.py --input outputs/sweep.json --output $@

outputs/path_sweep.json: scripts/path_sweep.py $(SWEEP_DEPS)
	$(PY) -u scripts/path_sweep.py --output $@

figs/path_evidence.png: outputs/path_sweep.json scripts/plot_path.py $(PLOT_DEPS)
	$(PY) scripts/plot_path.py --input outputs/path_sweep.json --output $@

outputs/position_readout_controls.json: scripts/position_readout.py $(SWEEP_DEPS)
	$(PY) -u scripts/position_readout.py --output $@

figs/position_readout_controls.png: outputs/position_readout_controls.json scripts/plot_position_readout.py $(PLOT_DEPS)
	$(PY) scripts/plot_position_readout.py --input outputs/position_readout_controls.json --output $@

outputs/remediation_offset.json: scripts/remediation_offset.py $(SWEEP_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/remediation_offset.py --output $@

figs/remediation_offset.png: outputs/remediation_offset.json scripts/plot_remediation_offset.py $(PLOT_DEPS)
	$(PY) scripts/plot_remediation_offset.py --input outputs/remediation_offset.json --output $@

outputs/cross_time_direction.json: scripts/cross_time_direction.py scripts/timestral_common_direction.py $(ROOT)/src/retrieval/geometry.py | outputs/remediation_offset.json outputs/timestral_common_direction.json
	$(PY) scripts/cross_time_direction.py --output $@

figs/cross_time_direction.png: outputs/cross_time_direction.json scripts/plot_cross_time_direction.py $(PLOT_DEPS)
	$(PY) scripts/plot_cross_time_direction.py --input outputs/cross_time_direction.json --output $@

outputs/global_direction_generalization.json: scripts/global_direction_generalization.py scripts/timestral_common_direction.py $(SWEEP_DEPS) $(ROOT)/src/retrieval/geometry.py | outputs/remediation_offset.json outputs/timestral_common_direction.json
	$(PY) -u scripts/global_direction_generalization.py --output $@

figs/global_direction_generalization.png: outputs/global_direction_generalization.json scripts/plot_global_direction_generalization.py $(PLOT_DEPS)
	$(PY) scripts/plot_global_direction_generalization.py --input outputs/global_direction_generalization.json --output $@

outputs/readout_nullspace.json: scripts/readout_nullspace.py scripts/global_direction_generalization.py scripts/timestral_common_direction.py $(SWEEP_DEPS) $(ROOT)/src/retrieval/geometry.py $(ROOT)/src/retrieval/readout.py | outputs/remediation_offset.json outputs/timestral_common_direction.json
	$(PY) -u scripts/readout_nullspace.py --output $@

figs/readout_nullspace.png: outputs/readout_nullspace.json scripts/plot_readout_nullspace.py $(PLOT_DEPS)
	$(PY) scripts/plot_readout_nullspace.py --input outputs/readout_nullspace.json --output $@

outputs/cross_a_routing.json: scripts/cross_a_routing.py scripts/readout_nullspace.py $(SWEEP_DEPS) | outputs/remediation_offset.json
	$(PY) -u scripts/cross_a_routing.py --output $@

figs/cross_a_routing.png: outputs/cross_a_routing.json scripts/plot_cross_a_routing.py $(PLOT_DEPS)
	$(PY) scripts/plot_cross_a_routing.py --input outputs/cross_a_routing.json --output $@

outputs/routing_mediation.json: scripts/routing_mediation.py scripts/cross_a_routing.py scripts/readout_nullspace.py $(SWEEP_DEPS) | outputs/remediation_offset.json
	$(PY) -u scripts/routing_mediation.py --output $@

figs/routing_mediation.png: outputs/routing_mediation.json scripts/plot_routing_mediation.py $(PLOT_DEPS)
	$(PY) scripts/plot_routing_mediation.py --input outputs/routing_mediation.json --output $@

outputs/rectifier_attribution.json: scripts/rectifier_attribution.py $(SWEEP_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/rectifier_attribution.py --output $@

figs/rectifier_attribution.png: outputs/rectifier_attribution.json scripts/plot_rectifier_attribution.py $(PLOT_DEPS)
	$(PY) scripts/plot_rectifier_attribution.py --input outputs/rectifier_attribution.json --output $@

outputs/timestral_common_direction.json: scripts/timestral_common_direction.py $(CASE_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/timestral_common_direction.py --output $@

figs/timestral_common_direction.png: outputs/timestral_common_direction.json scripts/plot_timestral_common_direction.py $(PLOT_DEPS)
	$(PY) scripts/plot_timestral_common_direction.py --input outputs/timestral_common_direction.json --output $@

outputs/timestral_circuit_attribution.json: scripts/timestral_circuit_attribution.py scripts/timestral_common_direction.py $(CASE_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/timestral_circuit_attribution.py --output $@

figs/timestral_circuit_attribution.png: outputs/timestral_circuit_attribution.json scripts/plot_timestral_circuit_attribution.py $(PLOT_DEPS)
	$(PY) scripts/plot_timestral_circuit_attribution.py --input outputs/timestral_circuit_attribution.json --output $@

outputs/timestral_boundary_screen.json: scripts/timestral_boundary_screen.py scripts/timestral_circuit_attribution.py scripts/timestral_common_direction.py $(CASE_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/timestral_boundary_screen.py --output $@

figs/timestral_boundary_screen.png: outputs/timestral_boundary_screen.json scripts/plot_timestral_boundary_screen.py $(PLOT_DEPS)
	$(PY) scripts/plot_timestral_boundary_screen.py --input outputs/timestral_boundary_screen.json --output $@

outputs/timestral_neuron_interventions.json: scripts/timestral_neuron_interventions.py scripts/timestral_boundary_screen.py scripts/timestral_common_direction.py $(CASE_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/timestral_neuron_interventions.py --output $@

figs/timestral_neuron_interventions.png: outputs/timestral_neuron_interventions.json scripts/plot_timestral_neuron_interventions.py $(PLOT_DEPS)
	$(PY) scripts/plot_timestral_neuron_interventions.py --input outputs/timestral_neuron_interventions.json --output $@

outputs/geometry_sweep.json: scripts/geometry_sweep.py $(SWEEP_DEPS) $(ROOT)/src/retrieval/geometry.py
	$(PY) -u scripts/geometry_sweep.py --output $@

figs/geometry_depth.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(PLOT_DEPS)
	$(PY) scripts/plot_geometry.py --input outputs/geometry_sweep.json --output $@

figs/geometry_position.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(PLOT_DEPS)
	$(PY) scripts/plot_geometry.py --positions --input outputs/geometry_sweep.json --output $@

figs/geometry_time_%.png: outputs/geometry_sweep.json scripts/plot_geometry.py $(PLOT_DEPS)
	$(PY) scripts/plot_geometry.py --layer-time $* --input outputs/geometry_sweep.json --output $@

clean:
	rm -rf outputs/* figs/*
