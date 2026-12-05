"""Tests for bit-exact training, multi-session resume, no-replay, evaluate, and compare."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from lab08_core import InventoryEnv, ShopParams, greedy_policy, legal_mask, run_q_learning
from shoplearn import GAMMA
from shoplearn.errors import ResumeMismatchError, ValidationError
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import compare_routes, evaluate_checkpoint, train_session


@pytest.mark.parametrize("fee,seed,days", [(0, 0, 500), (200, 3, 750), (300, 7, 1200)])
def test_train_matches_run_q_learning_exactly(
    tmp_path: Path, fee: int, seed: int, days: int
) -> None:
    out = tmp_path / "ckpt.json"
    ckpt = train_session(fee=fee, days=days, seed=seed, out_path=out)

    params = ShopParams(order_fixed_cost=fee)
    ref = run_q_learning(params, GAMMA, days, seed, epsilon_greedy, q_update)
    pol = greedy_policy(ckpt.q, legal_mask(params), "Q-learning")

    assert np.array_equal(pol.probs, ref.policy.probs)
    report = evaluate_checkpoint(out)
    assert report["score"] == ref.score
    assert report["days_trained"] == days


@pytest.mark.parametrize(
    "splits",
    [
        (1, 1),
        (100, 100),  # exact 100-day episode truncation boundary
        (73, 27),  # crosses boundary on final step
        (73, 55),  # crosses boundary mid-session
        (1, 99, 1, 150),  # 4 sessions spanning multiple boundaries
        (350, 650),
    ],
)
def test_resumed_training_is_bit_for_bit_identical(
    tmp_path: Path, splits: tuple[int, ...]
) -> None:
    total = sum(splits)
    once_path = tmp_path / "once.json"
    once = train_session(fee=200, days=total, seed=4, out_path=once_path)

    prev_path: Path | None = None
    last_ckpt = None
    for idx, chunk in enumerate(splits):
        next_path = tmp_path / f"part_{idx}.json"
        last_ckpt = train_session(
            fee=200, days=chunk, seed=4, out_path=next_path, resume_path=prev_path
        )
        prev_path = next_path

    assert last_ckpt is not None
    assert last_ckpt.days_trained == once.days_trained == total
    assert np.array_equal(last_ckpt.q, once.q)
    assert last_ckpt.q_sha256 == once.q_sha256
    assert np.array_equal(last_ckpt.visits, once.visits)
    assert last_ckpt.env_state == once.env_state
    assert last_ckpt.agent_rng_state == once.agent_rng_state


def test_resume_in_place_and_custom_hyperparameters(tmp_path: Path) -> None:
    once_path = tmp_path / "once.json"
    once = train_session(
        fee=100,
        days=250,
        seed=2,
        out_path=once_path,
        alpha=0.25,
        half_life=math.inf,
        epsilon=0.1,
    )

    ckpt_path = tmp_path / "inplace.json"
    train_session(
        fee=100,
        days=120,
        seed=2,
        out_path=ckpt_path,
        alpha=0.25,
        half_life=math.inf,
        epsilon=0.1,
    )
    # Omit optional hyperparameters on resume -> saved values must apply automatically
    resumed = train_session(
        fee=100,
        days=130,
        seed=2,
        out_path=ckpt_path,
        resume_path=ckpt_path,
    )
    assert resumed.alpha == 0.25
    assert math.isinf(resumed.half_life)
    assert resumed.epsilon == 0.1
    assert resumed.q_sha256 == once.q_sha256
    assert np.array_equal(resumed.q, once.q)


def test_resume_does_not_replay_earlier_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_path = tmp_path / "base.json"
    train_session(fee=200, days=500, seed=1, out_path=ckpt_path)

    step_calls = 0
    original_step = InventoryEnv.step

    def counting_step(self: InventoryEnv, action: int):
        nonlocal step_calls
        step_calls += 1
        return original_step(self, action)

    monkeypatch.setattr(InventoryEnv, "step", counting_step)

    out_path = tmp_path / "resumed.json"
    resumed = train_session(fee=200, days=50, seed=1, out_path=out_path, resume_path=ckpt_path)
    assert resumed.days_trained == 550
    assert step_calls == 50


@pytest.mark.parametrize(
    "override",
    [
        {"fee": 300},
        {"seed": 9},
        {"alpha": 0.4},
        {"half_life": 25.0},
        {"epsilon": 0.1},
    ],
)
def test_resume_mismatch_fails_and_does_not_write_out(
    tmp_path: Path, override: dict[str, object]
) -> None:
    base = tmp_path / "base.json"
    train_session(fee=200, days=100, seed=1, out_path=base, alpha=0.5, half_life=50.0, epsilon=0.2)

    out = tmp_path / "should_not_exist.json"
    kwargs: dict[str, object] = {
        "fee": 200,
        "days": 50,
        "seed": 1,
        "out_path": out,
        "resume_path": base,
    }
    kwargs.update(override)
    with pytest.raises(ResumeMismatchError):
        train_session(**kwargs)  # type: ignore[arg-type]
    assert not out.exists()


def test_evaluate_contract_and_q_sha256(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "eval.json"
    ckpt = train_session(fee=300, days=400, seed=0, out_path=ckpt_path)
    report = evaluate_checkpoint(ckpt_path)

    expected_sha = hashlib.sha256(np.ascontiguousarray(ckpt.q, dtype="<f8").tobytes()).hexdigest()
    assert report["days_trained"] == 400
    assert report["fee"] == 300
    assert report["seed"] == 0
    assert report["q_sha256"] == expected_sha
    assert len(report["policy"]) == 11
    assert all(isinstance(a, int) and 0 <= a <= 10 - s for s, a in enumerate(report["policy"]))
    assert abs(report["regret"] - (report["optimum"] - report["score"])) < 1e-12
    assert report["regret"] >= -1e-9


def test_compare_contract() -> None:
    summary = compare_routes(fee=200, days=500, n_seeds=2)
    assert summary["fee"] == 200
    assert summary["days"] == 500
    assert summary["n_seeds"] == 2
    assert abs(summary["optimum"] - 6065.5) < 0.1
    routes = {row["route"]: row for row in summary["routes"]}
    assert set(routes.keys()) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["value iteration"]["runs"] == 1
    assert routes["Q-learning"]["runs"] == 2
    assert routes["order-up-to sweep"]["runs"] == 2


def test_validation_rejects_bad_ranges(tmp_path: Path) -> None:
    out = tmp_path / "bad.json"
    with pytest.raises(ValidationError):
        train_session(fee=-1, days=10, seed=0, out_path=out)
    with pytest.raises(ValidationError):
        train_session(fee=0, days=0, seed=0, out_path=out)
    with pytest.raises(ValidationError):
        train_session(fee=0, days=10, seed=-1, out_path=out)
    with pytest.raises(ValidationError):
        train_session(fee=0, days=10, seed=0, out_path=out, alpha=0.0)
    with pytest.raises(ValidationError):
        train_session(fee=0, days=10, seed=0, out_path=out, half_life=0.0)
    with pytest.raises(ValidationError):
        train_session(fee=0, days=10, seed=0, out_path=out, epsilon=1.5)
    with pytest.raises(ValidationError):
        compare_routes(fee=0, days=100, n_seeds=1)
    assert not out.exists()
