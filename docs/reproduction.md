# Reproduction notes

## Implementation

The `mlr` package provides the training, replay and evaluation entry points. The shared feature transforms and numerical training kernels are in `pdm_cvr`.

`unified_online.py` is the main training engine. `sponsored_baselines.py` and `sponsored_mlr.py` preserve the Sponsored Search execution variants; the runner selects them automatically. The public configurations expose only Fixed-Wait, FNW, DDFM, MISS and MLR, together with the three mechanism variants.

## Method identifiers

| Paper name | Stored identifier |
| --- | --- |
| Fixed-Wait-H | `archive_wait120` |
| FNW | `archive_fnw` |
| DDFM | `archive_ddfm` |
| MISS | `archive_miss` |
| MLR | `mature_replay` |

`archive_wait120` is a legacy identifier. The waiting horizon is set by the dataset's executable configuration, not by interpreting the identifier as a universal 120-hour value.

The underlying delayed-feedback methods are credited in [references.bib](references.bib). This release contains the experiment implementation; it does not claim authorship of FNW, DDFM or MISS.

All main configurations use seeds 20260714 through 20260718. Keep the baseline group and its method order intact when reproducing an archived run: shared random-number state can make regrouped invocations numerically different.

## Temporal evaluation and metrics

Training proceeds through the full configured stream in predict-then-update order. `mlr-evaluate` applies the configured half-open assessment interval to saved predictions; it does not restart the model at the start of the assessment interval.

Probabilities are converted to float64 and clipped to `[1e-7, 1-1e-7]` for evaluation. PR-AUC is average precision. AUC is reported as null when only one label class is present. The evaluator reports every regime and identifies the regime with the highest LogLoss. Secondary scores in that selected row are not independently maximized or minimized across regimes. To follow the paper's separate worst-path endpoints, take the maximum Brier score and minimum AUC across the reported regimes for each seed before averaging over seeds.

Experimental result files and statistical hypothesis-testing scripts are not distributed.

## Interpretation and implementation boundaries

Sponsored Search is a five-seed development-stream extension without a later non-overlapping holdout. The other four datasets have later assessment intervals. Subsequent MerRec and Gowalla schedule searches followed inspection of earlier assessment results, although the subsequent candidate selection itself used development intervals. Those results should be described as exploratory follow-up evidence, not as a new confirmatory test.

The executable configurations determine replay eligibility. The schedule wrapper advances its replay clock from the interval start and uses `click_ts + H <= current_hour`.

Main and mechanism schedules are separate. In particular, the Online Retail II mechanism suite retains its original schedule rather than borrowing the later main-result schedule. Do not substitute one configuration for the other and call the result an unchanged ablation.

The release is checked with synthetic CPU runs and source comparisons. It does not claim that all full-size GPU experiments have been rerun during repository preparation. GPU type, numerical libraries and execution order can affect floating-point reproducibility. Use the original prediction archive for exact historical score verification; it is not bundled here.

## Running additional experiments

Copy a configuration to a new filename and use a new output directory. Retain the original main and mechanism configurations. Record the selection interval, seed set and any changed preprocessing before interpreting the new results.
