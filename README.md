# Mature-Label Replay

`MLR.py` · Python 3.12.7 · NumPy 2.2.5 · PyTorch 2.7.1

## Experiment settings

| Setting | Value |
|---|---|
| Online interval | 1 hour, prediction before feedback |
| Access paths | P1 ⊃ P2 ⊃ P3 ⊃ P4 |
| Validation | Five chronological folds on development data only |
| Selection | Mean rank across worst-regime LogLoss, ROC-AUC and PPV@10%, with equal weights |
| Configuration | One per learner, fixed before assessment |
| Primary metric | Maximum path LogLoss per run, mean and sample SD across runs |

## `online()`

| Input or output | Format |
|---|---|
| Initial state | MISS model and two AdamW optimizers |
| `times`, `outcomes` | Sorted event times and aligned outcome times, `np.inf` for no outcome within the final window |
| `views(rows)` | Dense `float32[N, 4, D]` and categorical `int64[N, 4, C]` tensors in P1–P4 order |
| Return | Pre-update probabilities `[N, 4]` and the updated model |
