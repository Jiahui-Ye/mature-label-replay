import json
import numpy as np
import pytest
from mlr.smoke import make_compact, smoke_config
from mlr.experiment import run, source_profile
from mlr.ablations import VARIANTS


@pytest.mark.parametrize("group", ["MLR", "MISS", "baselines", *VARIANTS])
def test_cpu_training_paths(tmp_path, group):
    compact = make_compact(tmp_path / "compact")
    config = smoke_config()
    config["provisional_hours"] = 1
    if group in VARIANTS:
        config["execution_groups"][group] = ["mature_replay"]
    result = run(config, compact, tmp_path / "runs", group, 7, "cpu")
    from pathlib import Path

    folder = Path(result["output"])
    assert result["rows"] == 32
    for method in config["execution_groups"][group]:
        with np.load(folder / f"predictions_{method}_seed_7.npz", allow_pickle=False) as data:
            assert data["probability"].shape == (32, 4)
            assert np.isfinite(data["probability"]).all()
            assert np.isin(data["y_true"], [0, 1]).all()
    receipt = json.loads((folder / "run.json").read_text())
    if group not in ("MISS", "baselines"):
        assert receipt["replay_stats"]["eligible_calls"] == 4
        assert receipt["replay_stats"]["pre_stream_reference_calls_observed"] == 2
    with pytest.raises(FileExistsError):
        run(config, compact, tmp_path / "runs", group, 7, "cpu")


@pytest.mark.parametrize(
    "method,expected", [("archive_fnw", "sponsored_baselines"), ("mature_replay", "sponsored_mlr")]
)
def test_sponsored_snapshot_and_restoration(method, expected):
    from pdm_cvr import architecture_override

    original = architecture_override.unified_online
    with source_profile("sponsored", [method]) as (engine, _):
        assert engine.__name__.endswith(expected)
        assert architecture_override.unified_online is engine
    assert architecture_override.unified_online is original


@pytest.mark.parametrize("method", ["archive_fnw", "mature_replay"])
def test_sponsored_training_paths(tmp_path, method):
    compact = make_compact(tmp_path / "compact")
    config = smoke_config()
    config.update(
        source_profile="sponsored",
        replay=None,
        replay_batch_size=8,
        execution_groups={"method": [method]},
    )
    result = run(config, compact, tmp_path / "runs", "method", 7, "cpu")
    assert result["rows"] == 32
