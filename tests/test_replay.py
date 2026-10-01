from types import SimpleNamespace
import numpy as np
import pytest
from mlr.replay import tuned_replay_context


def test_maturity_cadence_and_restore():
    arrays = SimpleNamespace(click_ts=np.arange(30, dtype=np.int64) * 3600)
    seen = []

    def original(state, transformer, current, indices):
        seen.append(indices.copy())
        return {"constraint_loss": 0.0}

    engine = SimpleNamespace(_mature_replay_step=original)
    state = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]), synth_optimizer=None
    )
    with tuned_replay_context(
        engine,
        arrays,
        stream_start_hour=12,
        final_label_horizon_hours=2,
        replay_batch_size=4,
        anchor_window_hours=4,
        replay_every_hours=2,
        replay_steps=2,
        recent_fraction=0.5,
        recent_window_hours=4,
        replay_lr_multiplier=0.1,
        seed=7,
        pre_stream_reference_calls=1,
    ) as stats:
        engine._mature_replay_step(state, None, arrays, np.array([0]))
        assert seen[-1].tolist() == [0]
        for call in range(5):
            before = len(seen)
            engine._mature_replay_step(state, None, arrays, np.array([999]))
            if call % 2:
                assert len(seen) == before
            else:
                assert len(seen) == before + 2
                for indices in seen[before:]:
                    assert np.all(arrays.click_ts[indices] + 2 * 3600 <= (12 + call) * 3600)
                    assert np.all((indices >= 6) & ((indices < 10) | (indices >= 12)))
            assert state.optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
        assert stats["executed_calls"] == 3
        assert stats["optimizer_steps"] == 6
        assert stats["pre_stream_reference_calls_observed"] == 1
    assert engine._mature_replay_step is original


def test_learning_rate_is_restored_after_failure():
    def fail(*args):
        raise RuntimeError("test failure")

    engine = SimpleNamespace(_mature_replay_step=fail)
    arrays = SimpleNamespace(click_ts=np.arange(30, dtype=np.int64) * 3600)
    state = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]), synth_optimizer=None
    )
    with pytest.raises(RuntimeError):
        with tuned_replay_context(
            engine,
            arrays,
            stream_start_hour=12,
            final_label_horizon_hours=2,
            replay_batch_size=4,
            anchor_window_hours=4,
            replay_every_hours=1,
            replay_steps=1,
            recent_fraction=0.5,
            recent_window_hours=4,
            replay_lr_multiplier=0.1,
            seed=7,
            pre_stream_reference_calls=0,
        ):
            engine._mature_replay_step(state, None, arrays, np.array([0]))
    assert state.optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    assert engine._mature_replay_step is fail
