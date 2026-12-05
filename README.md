# shoplearn — Resumable Inventory Shop RL CLI

`shoplearn` is a deterministic, resumable command-line reinforcement-learning tool for the CSS4007 single-product inventory shop (`lab08_core.py`, discount factor $\gamma = 0.95$). It implements value iteration's Bellman optimality backup and tabular Q-learning (`shoplearn.learners`), persists full training state in versioned integrity-checked checkpoints so multi-session runs are **bit-for-bit identical** to uninterrupted single-session runs, evaluates checkpoints against the exact infinite-horizon optimum, and compares all three Lab 07 routes.

## Requirements

- **Python 3.12**
- **Git**

## Setup (from a fresh clone)

```bash
git clone https://github.com/Bekw69/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
```

Activate the virtual environment and install pinned dependencies:

- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

After installation, `python -m shoplearn` is runnable directly from the repository root.

## Quick start: train, resume, evaluate, compare

### 1. Train and resume across sessions

```bash
# Session 1: train 15,000 days on the shop with delivery fee K = 300
python -m shoplearn train --fee 300 --days 15000 --seed 0 --out shop.json

# Session 2: resume in place for 15,000 more days (30,000 total, no replay)
python -m shoplearn train --fee 300 --days 15000 --seed 0 --resume shop.json --out shop.json
```

### 2. Evaluate a saved checkpoint

```bash
python -m shoplearn evaluate shop.json
```

Example output (one JSON object on stdout; matches a single 30,000-day run bit for bit):

```json
{"days_trained": 30000, "fee": 300, "seed": 0, "score": 5235.614187379433, "optimum": 5289.435260681757, "regret": 53.821073302324294, "policy": [6, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], "q_sha256": "2cced44fefcc63b08cc4fdefda0e0987809f4f6cde4b5193df2740b482e28b04"}
```

### 3. Compare all three routes (order-up-to sweep, value iteration, Q-learning)

```bash
python -m shoplearn compare --fee 300 --days 3000 --n-seeds 3
```

Prints one JSON object containing `fee`, `days`, `n_seeds`, `optimum`, and `routes` (with `route`, `runs`, `regret_mean`, `score_sd`, and full cost/score metrics from `Comparison.rows()`).

## CLI Reference

| Command | Arguments | Notes |
|---|---|---|
| `python -m shoplearn train` | `--fee F` (int $\ge 0$), `--days N` (int $\ge 1$), `--seed S` (int $\ge 0$), `--out FILE`, `[--resume FILE]`, `[--alpha A]` ($(0, 1]$, default `0.5`), `[--half-life H]` ($> 0$ or `inf`, default `50`), `[--epsilon E]` ($[0, 1]$, default `0.2`) | On `--resume`, `--fee` and `--seed` are required and must match the checkpoint; `--alpha`, `--half-life`, and `--epsilon` are optional (saved values apply) and must match if supplied. |
| `python -m shoplearn evaluate` | `FILE` | Prints one JSON object with `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy`, and `q_sha256`. |
| `python -m shoplearn compare` | `--fee F` (int $\ge 0$), `--days N` (int $\ge 1$), `--n-seeds K` (int $\ge 2$) | Runs `compare_strategies` over seeds `0..K-1` and prints one JSON object. |

Invalid arguments, missing/truncated/corrupted/unsupported checkpoints, and resume mismatches exit with a non-zero status code, print a short message on stderr with no Python traceback, and leave `--out` untouched.

## Running Tests and Linting

```bash
pytest -v
ruff check .
```

The test suite (54 tests) verifies:
- `check_bellman_backup` and `check_q_learning` on `shoplearn.learners` (`tests/test_learners.py`),
- bit-exact checkpoint round-trips, `half-life=inf`, and corruption/truncation/version rejection (`tests/test_checkpoint.py`),
- bit-for-bit equality between single-session and multi-session resumed runs across 100-day episode boundaries, exact parity with `lab08_core.run_q_learning`, and zero replay of earlier days (`tests/test_training.py`),
- end-to-end subprocess CLI behavior and clean error handling (`tests/test_cli.py`).

## Repository Layout

```text
.github/workflows/ci.yml   GitHub Actions CI (Python 3.12: ruff, pytest, CLI smoke check)
lab08_core.py              Supplied shop environment, harness, and self-checks (unchanged)
pyproject.toml             Package metadata, setuptools, pytest, and ruff configuration
requirements.txt           Exact pinned Python 3.12 dependencies (+ editable install)
DESIGN.md                  Architecture, storage, tooling, failure analysis, and AI-use notes
shoplearn/
  __init__.py              GAMMA = 0.95 and package version
  __main__.py              `python -m shoplearn` entry point
  learners.py              bellman_backup, epsilon_greedy, q_update
  checkpoint.py            Versioned JSON + IEEE-754 base64 checkpoint save/load
  trainer.py               Resumable Q-learning loop, evaluate, and compare logic
  cli.py                   argparse CLI and error boundary
  errors.py                Domain exception hierarchy
tests/
  test_learners.py
  test_checkpoint.py
  test_training.py
  test_cli.py
```
