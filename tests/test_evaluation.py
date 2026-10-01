import json
from pathlib import Path
import numpy as np
import pytest
from mlr.evaluation import evaluate, metrics
from mlr.experiment import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_probability_scores():
    actual = metrics([0, 1], [0.25, 0.75])
    assert actual["log_loss"] == pytest.approx(-np.log(0.75))
    assert actual["brier"] == pytest.approx(0.0625)
    assert actual["roc_auc"] == 1
    assert actual["pr_auc"] == 1


@pytest.mark.parametrize(
    "y,p",
    [
        ([], []),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [np.nan, 0.8]),
        ([0, 1], [-0.1, 0.8]),
        ([0, 1], [0.2]),
    ],
)
def test_invalid_scores(y, p):
    with pytest.raises(ValueError):
        metrics(y, p)


def test_one_class_is_not_a_fabricated_auc():
    assert metrics([0, 0], [0.1, 0.2])["roc_auc"] is None


def test_half_open_interval_and_all_views(tmp_path):
    path = tmp_path / "predictions.npz"
    np.savez(
        path,
        y_true=[0, 1, 0],
        click_hour=[5, 6, 7],
        probability=[[0.2, 0.3, 0.4, 0.5], [0.8, 0.7, 0.6, 0.5], [0.2, 0.2, 0.2, 0.2]],
    )
    result = evaluate(path, 5, 7)
    assert result["rows"] == 2
    assert result["positives"] == 1
    assert len(result["by_regime"]) == 4
    assert result["worst_logloss_regime"]["regime"] == "core_block"


def test_empty_interval(tmp_path):
    path = tmp_path / "predictions.npz"
    np.savez(path, y_true=[0], click_hour=[5], probability=[[0.2] * 4])
    with pytest.raises(ValueError):
        evaluate(path, 6, 7)


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "configs/main").glob("*.json"))
    + sorted((ROOT / "configs/ablations").glob("*.json")),
    ids=lambda p: p.parent.name + "-" + p.stem,
)
def test_reported_config_is_valid(path):
    config = load_config(path)
    assert len(config["seeds"]) == 5


def test_main_and_mechanism_retail_schedules_are_distinct():
    main = json.loads((ROOT / "configs/main/uci_online_retail_ii.json").read_text())
    mechanism = json.loads((ROOT / "configs/ablations/uci_online_retail_ii.json").read_text())
    assert main["replay"]["replay_steps"] == 3
    assert mechanism["replay"]["replay_steps"] == 2
