# regflow-cine-sr

**Private, unpublished research code.** This repository is not published work and is not licensed for public use or redistribution. Weights, datasets, run directories, paper/audit zip bundles, and reviewer-response documents are not included.

The first-party package `regflow_sr` is a registration-supervised super-resolution codebase for cardiac cine MRI. Training arms in `scripts/train_regflow_sr.py` include deterministic latent regression (`isoreg`), conditional / shortcut flow-matching variants, and ablations that add or remove bidirectional motion alignment and diffeomorphic motion losses.

This export is a **code-only slice**. The accompanying `REPRODUCIBILITY.md` describes a fuller audit bundle (frozen checkpoint digests, data split files, handoff tables, and manuscript artifacts). Those materials were intentionally left out of this repository.

## Layout

- `regflow_sr/` — library: codec, flow / Haar-temporal velocity, diffeomorphic registration, motion alignment and losses, data helpers, metrics, CLI
- `scripts/` — training, evaluation, queue, and paper-table drivers
- `eval/` — motion metrics, statistics, and plotting helpers
- `tests/` — unit tests (see limitations below)
- `REPRODUCIBILITY.md` — description of the original audit bundle, much of which is not in this repo

The laboratory tree also contained `baselines/`, `data/`, run directories, and paper bundles. They are not in this export.

## Install

Python 3.9+ is required. The laboratory environment that produced this code used **CPython 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch must match your local CPU or CUDA setup.

## Tests

```bash
python -m pytest tests/ -q
```

**Limitation:** several tests and training scripts import local packages that were not exported here, including `baselines` (SwinIR / BasicVSR++ / I2SB cine wrappers, among others) and `data.*` helpers such as `data.cine_datasets` and `data.prepare_acdc_noleak`. Those tests will fail in this slice until those modules are provided separately. Tests that only exercise `regflow_sr` components can be run by selecting files that do not import `baselines` or `data`.

Full training and paper-table reproduction also need datasets, checkpoints, and run outputs that are not in this repository.

## What was excluded

- `runs/`, `runs_v6_media/`, `runs_v7_media/`, `runs_v8_media/` and all `*.pt` / `*.pth` / `*.ckpt` weights
- `data/` (including split manifests and cached cine)
- Unpublished paper and audit zip files, `paper*` directories, `RESPONSE_TO_REVIEWERS*`, and deliverable handoff folders
- `baselines/` (omitted as a non-whitelist directory; it also contained `smoke_runs/`)

Many files under `scripts/` (and a few under `eval/` and `tests/`) still hard-code laboratory absolute paths, including interpreter paths and external checkpoint locations. This export does not rewrite those files. Replace the paths locally before running experiment scripts.

## License

All rights reserved; see `LICENSE`. This is unpublished research code and must not be treated as released or openly reusable software.
