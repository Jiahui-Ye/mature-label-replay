# Mature-Label Replay

Code for **Mature-Label Replay for online prediction with delayed outcomes and restricted feature access**.

MLR adds final-label replay to an online delayed-feedback learner. A replayed event is evaluated under each registered feature-access mask, using the same final outcome. The encoder, waiting-window heads and synthesizer are shared with the serving model.

## Installation

Use Python 3.12 and PyTorch 2.8. The full experiments were run with CUDA; the included smoke test runs on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c requirements-tested.txt -e ".[data,dev]"
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Install a PyTorch build appropriate for the machine before running the installation command if CUDA is required. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pytest
mlr-smoke --output runs/smoke
```

The smoke test generates synthetic events locally. No dataset, experimental result file, model checkpoint or sample-level prediction file is distributed with this repository.

## Data

The experiments use Sponsored Search, MerRec, SNAP Gowalla, UCI Online Retail II and Steam V2. Obtain the source files from their original providers. [Data preparation](docs/data.md) lists the sources, input files and preprocessing commands. Dataset terms remain those of the original providers; the software license does not relicense the data.

## Experiments

The configuration files contain the archived temporal partitions, five seeds, training settings and replay schedules. Run a complete stream first; evaluate its saved predictions on the specified assessment interval afterwards.

```bash
mlr-run --config configs/main/steam_v2.json --compact data/processed/steam_v2 --output runs --group MLR --seed 20260714 --device cuda
mlr-evaluate --config configs/main/steam_v2.json --predictions runs/main/steam_v2/MLR/seed_20260714/predictions_mature_replay_seed_20260714.npz
```

For MerRec, Gowalla, Online Retail II and Steam V2, the main groups are `baselines`, `MISS` and `MLR`. `baselines` runs Fixed-Wait-H, FNW and DDFM together, matching their archived execution order. Sponsored Search uses a separate invocation for each of `Fixed-Wait-H`, `FNW`, `DDFM`, `MISS` and `MLR`.

Repeat each group for the five seeds in its configuration. Each invocation refuses to reuse an existing run directory.

To inspect or execute a complete suite:

```bash
python scripts/run_suite.py --suite main --data-root data/processed --output runs --dry-run
python scripts/run_suite.py --suite main --data-root data/processed --output runs --device cuda
```

The launcher runs groups sequentially in separate processes. `--datasets` and `--seeds` restrict the run without changing a configuration.

The mechanism experiments use their own schedules, which need not equal the final main-experiment schedule:

```bash
mlr-run --config configs/ablations/steam_v2.json --compact data/processed/steam_v2 --output runs --group provisional_sync_all --seed 20260714 --device cuda
```

Available mechanism groups are `MLR`, `provisional_sync_all`, `mature_richest_only` and `mature_independent_regimes`.

## Evaluation and scope

The evaluator computes LogLoss, Brier score, ROC-AUC and PR-AUC for each access view and identifies the worst-LogLoss view. Experimental results and statistical hypothesis-testing scripts are not bundled. See [Reproduction notes](docs/reproduction.md) for method identifiers and evaluation conventions.

Sponsored Search has no separate later holdout. The later MerRec and Gowalla schedules were selected on development intervals after earlier assessment results had been inspected; those estimates are exploratory, not a new untouched confirmatory test. The source snapshots and schedules are retained to make the reported computation inspectable, including the implementation details noted in the reproduction document.

## Repository layout

```text
configs/                 Main, mechanism and preprocessing configurations
src/mlr/                 Public runners, replay schedules and evaluation
src/pdm_cvr/             Shared model, feature masks and training kernels
scripts/preprocessing/   Dataset-specific preparation
tests/                   Protocol, replay, evaluation and integration tests
docs/                    Data sources and reproduction notes
```

## Citation and license

Author information is provided in [CITATION.cff](CITATION.cff). Publication metadata can be added when a persistent article identifier is available.

The code is distributed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and scope.
