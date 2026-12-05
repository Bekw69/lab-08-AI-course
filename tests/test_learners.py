"""Unit tests for shoplearn.learners using lab08_core checks and edge cases."""

from __future__ import annotations

import numpy as np

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    legal_mask,
    run_value_iteration,
    transition_model,
)
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_backup_check() -> None:
    check_bellman_backup(bellman_backup)


def test_supplied_bellman_backup_check_with_delivery_fee() -> None:
    check_bellman_backup(bellman_backup, params=ShopParams(order_fixed_cost=300), gamma=GAMMA)


def test_bellman_backup_masks_illegal_actions() -> None:
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), GAMMA)
    assert q.shape == mask.shape
    assert np.all(np.isneginf(q[~mask]))
    assert np.all(np.isfinite(q[mask]))


def test_value_iteration_recovers_known_optima() -> None:
    vi_base = run_value_iteration(ShopParams(order_fixed_cost=0), GAMMA, bellman_backup)
    vi_fee = run_value_iteration(ShopParams(order_fixed_cost=300), GAMMA, bellman_backup)
    assert abs(vi_base.score - 8460.22099447514) < 1e-6
    assert abs(vi_fee.score - 5289.435260681757) < 1e-6


def test_supplied_q_learning_check() -> None:
    check_q_learning(epsilon_greedy, q_update)


def test_epsilon_greedy_ignores_illegal_entries_and_breaks_ties_low() -> None:
    mask = legal_mask(ShopParams())
    q = np.full(mask.shape, 999.0)  # deliberately huge junk in illegal entries
    q[5, :6] = [1.0, 5.0, 5.0, 2.0, 0.0, 3.0]
    rng = np.random.default_rng(42)
    assert epsilon_greedy(q, 5, 0.0, mask, rng) == 1


def test_q_update_ignores_illegal_next_state_entries() -> None:
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[6, :] = 0.0
    q[6, 5:] = 10_000.0  # illegal orders at stock=6 (only 0..4 fit)
    q[6, 2] = 20.0
    q_update(q, 3, 1, 5.0, 6, 0.5, 0.9, mask)
    expected = 0.0 + 0.5 * (5.0 + 0.9 * 20.0 - 0.0)
    assert abs(q[3, 1] - expected) < 1e-12
