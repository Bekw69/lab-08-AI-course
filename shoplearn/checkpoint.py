"""Versioned, bit-exact, integrity-checked checkpoint persistence.

Checkpoints are stored as strict RFC 8259 UTF-8 JSON (``allow_nan=False``):
- The Q-table is serialized as base64-encoded little-endian IEEE-754 ``float64`` bytes
  (preserving exact bit patterns, including ``-inf`` on illegal actions).
- ``half_life == inf`` is stored as the string ``"inf"``.
- Both ``q_sha256`` and ``payload_sha256`` are verified on load so truncated, corrupted, or
  partially modified files fail immediately with ``CheckpointError``.
- Writes are atomic (temp file in the target directory + ``os.replace``), so interrupting a
  write or failing before save never damages an existing file.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.errors import CheckpointError

FORMAT_VERSION = 1
_REQUIRED_KEYS = frozenset(
    {
        "format_version",
        "fee",
        "seed",
        "days_trained",
        "alpha",
        "half_life",
        "epsilon",
        "q_f64_b64",
        "q_sha256",
        "visits",
        "env_state",
        "agent_rng",
        "payload_sha256",
    }
)


def q_table_sha256(q: np.ndarray) -> str:
    """Return the exact SHA-256 hex digest required by the Lab 08 contract."""
    raw = np.ascontiguousarray(q, dtype="<f8").tobytes()
    return hashlib.sha256(raw).hexdigest()


def _canonical_payload_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_number(value: Any) -> bool:
    return type(value) in (int, float)


@dataclass(frozen=True)
class Checkpoint:
    """Complete state required to resume training bit-for-bit or evaluate a policy."""

    fee: int
    seed: int
    days_trained: int
    alpha: float
    half_life: float
    epsilon: float
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]

    @property
    def q_sha256(self) -> str:
        return q_table_sha256(self.q)

    def to_payload(self) -> dict[str, Any]:
        """Convert to a strict JSON-serializable dictionary with integrity digests."""
        raw_q = np.ascontiguousarray(self.q, dtype="<f8").tobytes()
        q_b64 = base64.b64encode(raw_q).decode("ascii")
        half_life_json: str | float = "inf" if math.isinf(self.half_life) else float(self.half_life)
        visits_int = np.asarray(self.visits, dtype=np.int64).tolist()
        body: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "fee": int(self.fee),
            "seed": int(self.seed),
            "days_trained": int(self.days_trained),
            "alpha": float(self.alpha),
            "half_life": half_life_json,
            "epsilon": float(self.epsilon),
            "q_f64_b64": q_b64,
            "q_sha256": hashlib.sha256(raw_q).hexdigest(),
            "visits": visits_int,
            "env_state": self.env_state,
            "agent_rng": self.agent_rng_state,
        }
        body["payload_sha256"] = _canonical_payload_digest(body)
        return body


def save_checkpoint(checkpoint: Checkpoint, path: str | Path) -> Path:
    """Atomically write ``checkpoint`` to ``path`` as UTF-8 JSON."""
    out_path = Path(path)
    if out_path.exists() and out_path.is_dir():
        raise CheckpointError(f"output path '{out_path}' is a directory")

    payload = checkpoint.to_payload()
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"

    tmp_path: Path | None = None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise CheckpointError(
            f"could not write checkpoint '{out_path}': {exc.strerror or exc}"
        ) from exc
    return out_path


def _parse_half_life(raw: Any) -> float:
    if raw == "inf":
        return math.inf
    if _is_strict_number(raw):
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    raise CheckpointError("checkpoint has invalid 'half_life' value")


def _validate_agent_rng_state(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CheckpointError("checkpoint 'agent_rng' must be a JSON object")
    try:
        probe = np.random.default_rng(0)
        probe.bit_generator.state = raw
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint has invalid agent RNG state: {exc}") from exc
    return raw


def _validate_env_state(raw: Any, params: ShopParams) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CheckpointError("checkpoint 'env_state' must be a JSON object")
    env = InventoryEnv(params)
    try:
        env.set_state(raw)
    except ValueError as exc:
        raise CheckpointError(f"checkpoint has invalid environment state: {exc}") from exc
    restored = env.get_state()
    if restored["stock"] is None or restored["rng"] is None:
        raise CheckpointError("checkpoint environment state was never reset")
    if restored["day"] >= params.horizon:
        raise CheckpointError("checkpoint environment state is already truncated")
    return restored


def _decode_q_table(raw_b64: Any, expected_sha: Any, mask: np.ndarray) -> np.ndarray:
    if not isinstance(raw_b64, str) or not isinstance(expected_sha, str):
        raise CheckpointError("checkpoint Q-table encoding or checksum is invalid")
    try:
        raw_bytes = base64.b64decode(raw_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise CheckpointError("checkpoint Q-table base64 data is corrupted") from exc

    expected_bytes = mask.size * 8
    if len(raw_bytes) != expected_bytes:
        raise CheckpointError(
            f"checkpoint Q-table has {len(raw_bytes)} bytes, expected {expected_bytes}"
        )
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise CheckpointError("checkpoint Q-table checksum mismatch (file is corrupted)")

    q = np.frombuffer(raw_bytes, dtype="<f8").reshape(mask.shape).copy()
    if not np.isfinite(q[mask]).all():
        raise CheckpointError("checkpoint Q-table contains non-finite values on legal actions")
    if not np.isneginf(q[~mask]).all():
        raise CheckpointError("checkpoint Q-table must hold -inf on illegal actions")
    return q


def _decode_visits(raw_visits: Any, mask: np.ndarray) -> np.ndarray:
    if not isinstance(raw_visits, list) or len(raw_visits) != mask.shape[0]:
        raise CheckpointError("checkpoint 'visits' has wrong shape")
    for row in raw_visits:
        if not isinstance(row, list) or len(row) != mask.shape[1]:
            raise CheckpointError("checkpoint 'visits' has wrong row length")
        for count in row:
            if not _is_strict_int(count) or count < 0:
                raise CheckpointError("checkpoint 'visits' must contain non-negative integers")
    visits = np.asarray(raw_visits, dtype=np.float64)
    if (visits[~mask] != 0).any():
        raise CheckpointError("checkpoint 'visits' has nonzero counts on illegal actions")
    return visits


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Load and thoroughly validate a checkpoint from ``path``."""
    in_path = Path(path)
    if not in_path.exists():
        raise CheckpointError(f"checkpoint file not found: '{in_path}'")
    if in_path.is_dir():
        raise CheckpointError(f"checkpoint path is a directory: '{in_path}'")

    try:
        raw_text = in_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"checkpoint '{in_path}' is not valid UTF-8 text") from exc
    except OSError as exc:
        raise CheckpointError(
            f"could not read checkpoint '{in_path}': {exc.strerror or exc}"
        ) from exc

    if not raw_text.strip():
        raise CheckpointError(f"checkpoint '{in_path}' is empty")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(
            f"checkpoint '{in_path}' is damaged or truncated JSON (line {exc.lineno})"
        ) from exc

    if not isinstance(data, dict):
        raise CheckpointError(f"checkpoint '{in_path}' must contain a JSON object")

    version = data.get("format_version")
    if not _is_strict_int(version):
        raise CheckpointError(f"checkpoint '{in_path}' is missing a valid integer format_version")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"unsupported checkpoint format_version {version} (expected {FORMAT_VERSION})"
        )

    missing = sorted(_REQUIRED_KEYS - data.keys())
    if missing:
        raise CheckpointError(
            f"checkpoint '{in_path}' is missing required fields: {', '.join(missing)}"
        )

    saved_digest = data["payload_sha256"]
    if not isinstance(saved_digest, str):
        raise CheckpointError("checkpoint 'payload_sha256' must be a string")
    body_without_digest = {k: v for k, v in data.items() if k != "payload_sha256"}
    try:
        computed_digest = _canonical_payload_digest(body_without_digest)
    except ValueError as exc:
        raise CheckpointError(
            "checkpoint contains non-standard JSON values (NaN/Infinity)"
        ) from exc
    if computed_digest != saved_digest:
        raise CheckpointError(
            f"checkpoint '{in_path}' failed integrity check (damaged or modified)"
        )

    fee = data["fee"]
    seed = data["seed"]
    days_trained = data["days_trained"]
    if not _is_strict_int(fee) or fee < 0:
        raise CheckpointError("checkpoint 'fee' must be an integer >= 0")
    if not _is_strict_int(seed) or seed < 0:
        raise CheckpointError("checkpoint 'seed' must be an integer >= 0")
    if not _is_strict_int(days_trained) or days_trained < 1:
        raise CheckpointError("checkpoint 'days_trained' must be an integer >= 1")

    raw_alpha = data["alpha"]
    if not _is_strict_number(raw_alpha) or not (0.0 < float(raw_alpha) <= 1.0):
        raise CheckpointError("checkpoint 'alpha' must be in (0, 1]")
    alpha = float(raw_alpha)

    half_life = _parse_half_life(data["half_life"])

    raw_epsilon = data["epsilon"]
    if not _is_strict_number(raw_epsilon) or not (0.0 <= float(raw_epsilon) <= 1.0):
        raise CheckpointError("checkpoint 'epsilon' must be in [0, 1]")
    epsilon = float(raw_epsilon)

    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)

    q = _decode_q_table(data["q_f64_b64"], data["q_sha256"], mask)
    visits = _decode_visits(data["visits"], mask)
    if int(visits.sum()) != days_trained:
        raise CheckpointError(
            f"checkpoint visit count ({int(visits.sum())}) does not match "
            f"days_trained ({days_trained})"
        )
    env_state = _validate_env_state(data["env_state"], params)
    agent_rng_state = _validate_agent_rng_state(data["agent_rng"])

    return Checkpoint(
        fee=fee,
        seed=seed,
        days_trained=days_trained,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        q=q,
        visits=visits,
        env_state=env_state,
        agent_rng_state=agent_rng_state,
    )
