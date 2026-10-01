import json
import numpy as np
import torch
from pdm_cvr.online import interval_from_sorted, window_arrivals
from pdm_cvr.joint_neural import MaskTransformer
from pdm_cvr.architecture_override import policy_model_class
from mlr.smoke import make_compact


def test_interval_boundaries():
    assert interval_from_sorted(np.array([0, 10, 10, 19, 20]), 10, 20).tolist() == [1, 2, 3]


def test_future_outcomes_do_not_change_early_labels():
    click = np.array([0, 5, 10])
    pay = np.array([8, 20, -1])
    indices, labels = window_arrivals(click, pay, 10, 10, 20)
    assert indices.tolist() == [0, 1]
    assert labels.tolist() == [1.0, 0.0]


def test_masking_and_shared_model_shape(tmp_path):
    directory = make_compact(tmp_path / "compact")
    metadata = json.loads((directory / "metadata.json").read_text())
    transform = MaskTransformer(metadata, torch.device("cpu"))
    numeric = torch.ones(4, 2)
    categories = torch.ones(4, 3, dtype=torch.long)
    groups = torch.zeros(4, 5)
    regimes = torch.arange(4)
    n, missing, c, g = transform.transform(numeric, categories, groups, regimes)
    assert n[3].tolist() == [1.0, 0.0]
    assert c[3].tolist() == [0, 0, 0]
    assert missing[3].tolist() == [False, True]
    assert g[3].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]
    model = policy_model_class((192, 96))(metadata["categorical_buckets"], 2, 2)
    assert tuple(model(n, missing, c, g, regimes).shape) == (4, 2)
