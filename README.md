# RegFlow Cine SR

Registration-supervised super-resolution for cardiac cine MRI.

配准监督的心脏电影磁共振超分辨率。

**Unpublished research code** by Quantao Shi (石全涛). This is not a published paper, not a complete reproduction bundle, and not a license to reuse or redistribute the work. Weights, datasets, run directories, and manuscripts are not included.

## Method

The `regflow_sr` package implements a registration-supervised cine super-resolution pipeline: the training and evaluation scripts live under `scripts/` and `eval/`. This repository is a code-and-tests slice of a laboratory project.

## Layout

- `regflow_sr/` — main package
- `scripts/` — training and experiment entry points
- `eval/` — evaluation helpers
- `tests/` — unit tests
- `REPRODUCIBILITY.md` — notes written for a fuller audit package that is **not** included here

## Install

The original laboratory environment used CPython 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a PyTorch wheel that matches your CPU or CUDA setup.

## Tests

```bash
python -m pytest tests/ -q
```

Several tests and training scripts import local packages that were not exported, including `baselines` and `data.*` helpers. Those tests will fail in this slice until those modules are provided separately. Tests that only exercise `regflow_sr` can be run by selecting files that do not import `baselines` or `data`.

Full training and table reproduction also need datasets, checkpoints, and run outputs that are not in this repository.

## What is not in this repo

- Checkpoints and run directories
- Datasets and split caches
- Unpublished manuscripts, audit zip files, and reviewer-response documents
- The `baselines/` tree

Some files under `scripts/`, `eval/`, and `tests/` still contain local absolute paths. Replace those paths locally before running experiment scripts.

## License

All rights reserved; see `LICENSE`.
