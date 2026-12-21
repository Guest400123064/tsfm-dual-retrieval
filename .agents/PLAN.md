# Plan

## Status

- Repo setup done: `pyproject.toml`, `uv.lock`, `.venv`, `.pre-commit-config.yaml`,
  `.gitignore`, `.agents/AGENTS.md`.
- Experiments not started: `experiments/` is empty, `src/retrieval/` has only the
  package `__init__.py`.
- Master plan: [`docs/README.md`](../docs/README.md) (four-act storyline, hypotheses
  H1–H3, Experiments 1–6).
- Models for inference: TimesFM 2.5, Timestral, Chronos-Bolt. `ci-proto` (Mamba-3)
  comparisons are part of the plan but not yet wired in.

## Next

- Pick the first experiment from `docs/README.md` (Experiment 1 appears first) and
  scaffold `experiments/<NN>_<slug>/` following the layout in
  [`AGENTS.md`](./AGENTS.md).
