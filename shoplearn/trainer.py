"""Training, resumable checkpoint execution, evaluation, and route comparison."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn import GAMMA
from shoplearn.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from shoplearn.errors import ResumeMismatchError, ValidationError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

DEFAULT_ALPHA: float = 0.5
DEFAULT_HALF_LIFE: float = 50.0
DEFAULT_EPSILON: float = 0.2


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def validate_alpha(alpha: float) -> float:
    """Validate step size ``alpha`` in ``(0, 1]``."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValidationError(f"alpha must be a number in (0, 1], got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValidationError(f"alpha must be in (0, 1], got {alpha!r}")
    return val


def validate_half_life(half_life: float) -> float:
    """Validate ``half_life > 0`` (with ``+inf`` allowed for a constant step size)."""
    if isinstance(half_life, bool) or not isinstance(half_life, (int, float)):
        raise ValidationError(f"half-life must be > 0 or inf, got {half_life!r}")
    val = float(half_life)
    if math.isnan(val) or val <= 0.0:
        raise ValidationError(f"half-life must be > 0 or inf, got {half_life!r}")
    return val


def validate_epsilon(epsilon: float) -> float:
    """Validate exploration rate ``epsilon`` in ``[0, 1]``."""
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValidationError(f"epsilon must be a number in [0, 1], got {epsilon!r}")
    val = float(epsilon)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValidationError(f"epsilon must be in [0, 1], got {epsilon!r}")
    return val


def _check_resume_match(
    prev: Checkpoint,
    *,
    fee: int,
    seed: int,
    alpha: float | None,
    half_life: float | None,
    epsilon: float | None,
) -> None:
    if prev.fee != fee:
        raise ResumeMismatchError(
            f"cannot resume: --fee {fee} does not match checkpoint fee {prev.fee}"
        )
    if prev.seed != seed:
        raise ResumeMismatchError(
            f"cannot resume: --seed {seed} does not match checkpoint seed {prev.seed}"
        )
    if alpha is not None and alpha != prev.alpha:
        raise ResumeMismatchError(
            f"cannot resume: --alpha {alpha} does not match checkpoint alpha {prev.alpha}"
        )
    if half_life is not None and half_life != prev.half_life:
        raise ResumeMismatchError(
            f"cannot resume: --half-life {half_life} does not match "
            f"checkpoint half-life {prev.half_life}"
        )
    if epsilon is not None and epsilon != prev.epsilon:
        raise ResumeMismatchError(
            f"cannot resume: --epsilon {epsilon} does not match checkpoint epsilon {prev.epsilon}"
        )


def train_session(
    *,
    fee: int,
    days: int,
    seed: int,
    out_path: str | Path,
    resume_path: str | Path | None = None,
    alpha: float | None = None,
    half_life: float | None = None,
    epsilon: float | None = None,
) -> Checkpoint:
    """Train tabular Q-learning for ``days`` new days and save a bit-exact checkpoint.

    When ``resume_path`` is ``None``, the trajectory matches ``lab08_core.run_q_learning``
    exactly. When ``resume_path`` is provided, training continues directly from the saved
    Q-table, visit counts, environment state, and RNG state without replaying earlier days.
    """
    fee = _require_int(fee, "--fee", minimum=0)
    days = _require_int(days, "--days", minimum=1)
    seed = _require_int(seed, "--seed", minimum=0)
    checked_alpha = None if alpha is None else validate_alpha(alpha)
    checked_half_life = None if half_life is None else validate_half_life(half_life)
    checked_epsilon = None if epsilon is None else validate_epsilon(epsilon)

    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)
    env = InventoryEnv(params)

    if resume_path is None:
        eff_alpha = DEFAULT_ALPHA if checked_alpha is None else checked_alpha
        eff_half_life = DEFAULT_HALF_LIFE if checked_half_life is None else checked_half_life
        eff_epsilon = DEFAULT_EPSILON if checked_epsilon is None else checked_epsilon

        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        q = np.zeros(mask.shape, dtype=np.float64)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.float64)
        state, _ = env.reset(seed=env_seed)
        days_before = 0
    else:
        prev = load_checkpoint(resume_path)
        _check_resume_match(
            prev,
            fee=fee,
            seed=seed,
            alpha=checked_alpha,
            half_life=checked_half_life,
            epsilon=checked_epsilon,
        )
        eff_alpha = prev.alpha
        eff_half_life = prev.half_life
        eff_epsilon = prev.epsilon

        env.set_state(prev.env_state)
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = prev.agent_rng_state
        q = prev.q.copy()
        visits = prev.visits.copy()
        state = int(prev.env_state["stock"])
        days_before = prev.days_trained

    for _ in range(days):
        action = int(epsilon_greedy(q, state, eff_epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = eff_alpha / (1.0 + visits[state, action] / eff_half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    checkpoint = Checkpoint(
        fee=fee,
        seed=seed,
        days_trained=days_before + days,
        alpha=eff_alpha,
        half_life=eff_half_life,
        epsilon=eff_epsilon,
        q=q,
        visits=visits,
        env_state=env.get_state(),
        agent_rng_state=agent_rng.bit_generator.state,
    )
    save_checkpoint(checkpoint, out_path)
    return checkpoint


def evaluate_checkpoint(path: str | Path) -> dict[str, Any]:
    """Evaluate a saved checkpoint against the exact infinite-horizon scoring rule."""
    ckpt = load_checkpoint(path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    policy = greedy_policy(ckpt.q, mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": ckpt.days_trained,
        "fee": ckpt.fee,
        "seed": ckpt.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(action) for action in policy.probs.argmax(axis=1).tolist()],
        "q_sha256": ckpt.q_sha256,
    }


def compare_routes(*, fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """Run all three Lab 07 routes via ``compare_strategies`` and return JSON-ready summary."""
    fee = _require_int(fee, "--fee", minimum=0)
    days = _require_int(days, "--days", minimum=1)
    n_seeds = _require_int(n_seeds, "--n-seeds", minimum=2)

    params = ShopParams(order_fixed_cost=fee)
    comparison = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=tuple(range(n_seeds)),
    )
    return {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": comparison.optimum,
        "routes": comparison.rows(),
    }
