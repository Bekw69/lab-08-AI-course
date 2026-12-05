"""End-to-end subprocess CLI tests verifying the exact Lab 08 contract."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_train_resume_evaluate_bit_exact(tmp_path: Path) -> None:
    once_ckpt = tmp_path / "once.json"
    part_ckpt = tmp_path / "part.json"

    r_once = _run_cli(
        "train", "--fee", "200", "--days", "350", "--seed", "5", "--out", str(once_ckpt)
    )
    assert r_once.returncode == 0, r_once.stderr

    r_p1 = _run_cli(
        "train", "--fee", "200", "--days", "140", "--seed", "5", "--out", str(part_ckpt)
    )
    assert r_p1.returncode == 0, r_p1.stderr

    r_p2 = _run_cli(
        "train",
        "--fee",
        "200",
        "--days",
        "210",
        "--seed",
        "5",
        "--resume",
        str(part_ckpt),
        "--out",
        str(part_ckpt),
    )
    assert r_p2.returncode == 0, r_p2.stderr

    e_once = _run_cli("evaluate", str(once_ckpt))
    e_part = _run_cli("evaluate", str(part_ckpt))
    assert e_once.returncode == 0, e_once.stderr
    assert e_part.returncode == 0, e_part.stderr

    j_once = json.loads(e_once.stdout)
    j_part = json.loads(e_part.stdout)

    required = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"}
    assert required.issubset(j_once.keys())
    assert j_once == j_part
    assert j_part["days_trained"] == 350
    assert j_part["fee"] == 200
    assert j_part["seed"] == 5
    assert len(j_part["policy"]) == 11


def test_cli_determinism_same_input_same_output(tmp_path: Path) -> None:
    c1 = tmp_path / "run1.json"
    c2 = tmp_path / "run2.json"
    r1 = _run_cli("train", "--fee", "300", "--days", "250", "--seed", "2", "--out", str(c1))
    r2 = _run_cli("train", "--fee", "300", "--days", "250", "--seed", "2", "--out", str(c2))
    assert r1.returncode == 0
    assert r2.returncode == 0

    j1 = json.loads(_run_cli("evaluate", str(c1)).stdout)
    j2 = json.loads(_run_cli("evaluate", str(c2)).stdout)
    assert j1 == j2


def test_cli_half_life_inf_and_resume_omitted_hyperparams(tmp_path: Path) -> None:
    ckpt = tmp_path / "const_alpha.json"
    r1 = _run_cli(
        "train",
        "--fee",
        "0",
        "--days",
        "80",
        "--seed",
        "0",
        "--alpha",
        "0.25",
        "--half-life",
        "inf",
        "--epsilon",
        "0.15",
        "--out",
        str(ckpt),
    )
    assert r1.returncode == 0, r1.stderr

    r2 = _run_cli(
        "train",
        "--fee",
        "0",
        "--days",
        "70",
        "--seed",
        "0",
        "--resume",
        str(ckpt),
        "--out",
        str(ckpt),
    )
    assert r2.returncode == 0, r2.stderr

    rep = json.loads(_run_cli("evaluate", str(ckpt)).stdout)
    assert rep["days_trained"] == 150


def test_cli_compare_prints_valid_json(tmp_path: Path) -> None:
    del tmp_path
    res = _run_cli("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["fee"] == 200
    assert data["days"] == 500
    assert data["n_seeds"] == 2
    assert isinstance(data["optimum"], float)
    assert len(data["routes"]) == 3
    names = {row["route"] for row in data["routes"]}
    assert names == {"order-up-to sweep", "value iteration", "Q-learning"}
    for row in data["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"}.issubset(row.keys())


@pytest.mark.parametrize(
    "bad_args",
    [
        ("train", "--fee", "-1", "--days", "10", "--seed", "0"),
        ("train", "--fee", "0", "--days", "0", "--seed", "0"),
        ("train", "--fee", "0", "--days", "10", "--seed", "-2"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "0"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "1.5"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "nan"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--half-life", "0"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--half-life=-inf"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--half-life", "nan"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--epsilon", "-0.1"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--epsilon", "1.1"),
        ("train", "--fee", "0", "--days", "10"),  # missing --seed
    ],
)
def test_cli_bad_train_arguments_fail_cleanly_without_writing_out(
    tmp_path: Path, bad_args: tuple[str, ...]
) -> None:
    out = tmp_path / "never_created.json"
    res = _run_cli(*bad_args, "--out", str(out))
    assert res.returncode != 0
    assert res.stderr.strip() != ""
    assert "Traceback" not in res.stderr
    assert "Traceback" not in res.stdout
    assert not out.exists()


def test_cli_bad_compare_arguments_fail_cleanly() -> None:
    for bad in [
        ("compare", "--fee", "0", "--days", "100", "--n-seeds", "1"),
        ("compare", "--fee", "-5", "--days", "100", "--n-seeds", "2"),
        ("compare", "--fee", "0", "--days", "0", "--n-seeds", "2"),
    ]:
        res = _run_cli(*bad)
        assert res.returncode != 0
        assert res.stderr.strip() != ""
        assert "Traceback" not in res.stderr


def test_cli_missing_damaged_and_wrong_version_checkpoint_fail_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    out = tmp_path / "out.json"

    for cmd in [
        ("evaluate", str(missing)),
        (
            "train",
            "--fee",
            "0",
            "--days",
            "10",
            "--seed",
            "0",
            "--resume",
            str(missing),
            "--out",
            str(out),
        ),
    ]:
        res = _run_cli(*cmd)
        assert res.returncode != 0
        assert res.stderr.strip() != ""
        assert "Traceback" not in res.stderr
        assert not out.exists()

    # Create valid checkpoint, then produce truncated and bad-version variants
    good = tmp_path / "good.json"
    r_good = _run_cli("train", "--fee", "0", "--days", "20", "--seed", "0", "--out", str(good))
    assert r_good.returncode == 0
    raw = good.read_text(encoding="utf-8")

    truncated = tmp_path / "truncated.json"
    truncated.write_text(raw[:120], encoding="utf-8")

    bad_ver = tmp_path / "bad_ver.json"
    payload = json.loads(raw)
    payload["format_version"] = 999
    bad_ver.write_text(json.dumps(payload), encoding="utf-8")

    for bad_file in (truncated, bad_ver):
        r_eval = _run_cli("evaluate", str(bad_file))
        assert r_eval.returncode != 0
        assert r_eval.stderr.strip() != ""
        assert "Traceback" not in r_eval.stderr

        r_res = _run_cli(
            "train",
            "--fee",
            "0",
            "--days",
            "10",
            "--seed",
            "0",
            "--resume",
            str(bad_file),
            "--out",
            str(out),
        )
        assert r_res.returncode != 0
        assert r_res.stderr.strip() != ""
        assert "Traceback" not in r_res.stderr
        assert not out.exists()


def test_cli_resume_mismatch_fails_cleanly_without_touching_out(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    out = tmp_path / "out.json"
    assert (
        _run_cli(
            "train",
            "--fee",
            "200",
            "--days",
            "50",
            "--seed",
            "3",
            "--alpha",
            "0.4",
            "--half-life",
            "25",
            "--epsilon",
            "0.1",
            "--out",
            str(base),
        ).returncode
        == 0
    )

    mismatches = [
        ("--fee", "300", "--seed", "3"),
        ("--fee", "200", "--seed", "4"),
        ("--fee", "200", "--seed", "3", "--alpha", "0.5"),
        ("--fee", "200", "--seed", "3", "--half-life", "50"),
        ("--fee", "200", "--seed", "3", "--epsilon", "0.2"),
    ]
    for extra in mismatches:
        res = _run_cli(
            "train",
            "--days",
            "25",
            *extra,
            "--resume",
            str(base),
            "--out",
            str(out),
        )
        assert res.returncode != 0
        assert res.stderr.strip() != ""
        assert "Traceback" not in res.stderr
        assert not out.exists()
