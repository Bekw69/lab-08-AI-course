"""Core learning primitives ported from Lab 07.

Exports the three required functions with the signatures expected by ``lab08_core``:
- ``bellman_backup(p_next, reward, mask, v, gamma) -> np.ndarray``
- ``epsilon_greedy(q, state, epsilon, mask, rng) -> int``
- ``q_update(q, state, action, reward, next_state, alpha, gamma, mask) -> None``
"""

from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return one-step Bellman lookahead ``q[s, a]`` of shape ``(states, actions)``.

    Illegal ``(state, action)`` pairs (where ``mask`` is ``False``) are set to ``-np.inf``.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Choose a legal order for ``state`` using an epsilon-greedy rule.

    With probability ``epsilon`` returns a uniformly random legal order; otherwise returns
    the highest-valued legal order (breaking ties toward the smaller order).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    masked_q = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(masked_q))


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update ``q[state, action]`` in place with one off-policy TD(0) Q-learning step."""
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
