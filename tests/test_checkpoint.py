"""Unit tests for versioned checkpoint serialization, integrity, and error handling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.checkpoint import (
    FORMAT_VERSION,
    Checkpoint,
    load_checkpoint,
    q_table_sha256,
    save_checkpoint,
)
from shoplearn.errors import CheckpointError


def _sample_checkpoint(*, half_life: float = 50.0) -> Checkpoint:
    params = ShopParams(order_fixed_cost=200)
    mask = legal_mask(params)
    env = InventoryEnv(params)
    env_seed, agent_seed = np.random.SeedSequence(7).spawn(2)
    env.reset(seed=env_seed)
    env.step(2)
    agent_rng = np.random.default_rng(agent_seed)
    agent_rng.random()

    q = np.zeros(mask.shape, dtype=np.float64)
    q[mask] = np.linspace(-123.456789012345, 987.654321098765, int(mask.sum()))
    q[~mask] = -np.inf

    visits = np.zeros(mask.shape, dtype=np.float64)
    visits[5, 2] = 1.0

    return Checkpoint(
        fee=200,
        seed=7,
        days_trained=1,
        alpha=0.5,
        half_life=half_life,
        epsilon=0.2,
        q=q,
        visits=visits,
        env_state=env.get_state(),
        agent_rng_state=agent_rng.bit_generator.state,
    )


def test_roundtrip_is_bit_exact(tmp_path: Path) -> None:
    ckpt = _sample_checkpoint()
    out = tmp_path / "model.json"
    save_checkpoint(ckpt, out)
    loaded = load_checkpoint(out)

    assert loaded.fee == ckpt.fee
    assert loaded.seed == ckpt.seed
    assert loaded.days_trained == ckpt.days_trained
    assert loaded.alpha == ckpt.alpha
    assert loaded.half_life == ckpt.half_life
    assert loaded.epsilon == ckpt.epsilon
    assert np.array_equal(loaded.q, ckpt.q)
    assert loaded.q_sha256 == ckpt.q_sha256 == q_table_sha256(ckpt.q)
    assert np.array_equal(loaded.visits, ckpt.visits)
    assert loaded.env_state == ckpt.env_state
    assert loaded.agent_rng_state == ckpt.agent_rng_state


def test_roundtrip_preserves_infinite_half_life(tmp_path: Path) -> None:
    ckpt = _sample_checkpoint(half_life=math.inf)
    out = tmp_path / "inf.json"
    save_checkpoint(ckpt, out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["half_life"] == "inf"
    loaded = load_checkpoint(out)
    assert math.isinf(loaded.half_life) and loaded.half_life > 0


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "does_not_exist.json")


def test_load_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="directory"):
        load_checkpoint(tmp_path)


def test_load_empty_and_truncated_file_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(CheckpointError, match="empty"):
        load_checkpoint(empty)

    good = tmp_path / "good.json"
    save_checkpoint(_sample_checkpoint(), good)
    truncated = tmp_path / "truncated.json"
    content = good.read_text(encoding="utf-8")
    truncated.write_text(content[: len(content) // 2], encoding="utf-8")
    with pytest.raises(CheckpointError, match="truncated|damaged"):
        load_checkpoint(truncated)


def test_load_binary_garbage_raises(tmp_path: Path) -> None:
    bad = tmp_path / "garbage.bin"
    bad.write_bytes(b"\xff\xfe\x00\x80not-utf8")
    with pytest.raises(CheckpointError, match="UTF-8"):
        load_checkpoint(bad)


def test_load_unsupported_format_version_raises(tmp_path: Path) -> None:
    path = tmp_path / "future.json"
    payload = _sample_checkpoint().to_payload()
    payload["format_version"] = FORMAT_VERSION + 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="unsupported checkpoint format_version"):
        load_checkpoint(path)


def test_load_tampered_payload_fails_integrity_check(tmp_path: Path) -> None:
    path = tmp_path / "tampered.json"
    save_checkpoint(_sample_checkpoint(), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fee"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="integrity check"):
        load_checkpoint(path)


def test_save_to_directory_fails_cleanly(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="directory"):
        save_checkpoint(_sample_checkpoint(), tmp_path)
