# PbPb_vs_pp

This project compares pp and PbPb jet events with a configurable machine-learning pipeline for observable-level, particle-level, and combined features.

## Supported workflows

- Inspect NPZ datasets
- Create file-level train/test and cross-validation splits
- Check observable and particle datasets
- Print configuration summaries
- Train EFN, MEFN, OEFN, MLP, BERT, RoBERTa, or Mamba models

## Setup

```bash
python -m pip install -r requirements.txt
```

The default dataset path in `configs/default.yaml` points to a local or HPC data location. Override it with `--data-root` and update the YAML configuration for your environment.

## Usage

```bash
python main.py --mode inspect --n 5
python main.py --mode make_splits
python main.py --mode check_obsv
python main.py --mode check_parts
python main.py --mode summary
python main.py --mode train
```

Pass a different configuration file with `--config`.

## Repository layout

- `main.py` - command-line entry point
- `configs/` - experiment configuration
- `data/` - dataset and split helpers
- `models/` - model definitions
- `runners/` - training runners
- `scripts/` - setup and analysis utilities
- `outputs/` - generated splits, logs, predictions, plots, and checkpoints

## About me

Hi, I'm **Orhan Ugur** ([@orhanGH](https://github.com/orhanGH)). This repository is part of my work in machine learning, physics, data processing, and software development.
