# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q-table `q` (`(11, 11)` float64, `-inf` on illegal orders) | **Saved** (`q_f64_b64`, raw `<f8` IEEE-754 bytes) | Core learned values; raw bytes guarantee bit-for-bit continuity and exact `q_sha256` without floating-point formatting drift. |
| Visit counts `visits` (`(11, 11)` non-negative ints) | **Saved** | The decaying step size $\alpha / (1 + n / H)$ depends on each `(state, action)` pair's exact cumulative visit count $n$. |
| Environment state (`stock`, `day`, demand RNG state) | **Saved** (`env.get_state()`) | Needed to continue from the exact morning stock, episode day counter (`0..99`), and demand stream across 100-day truncation boundaries. |
| Exploration RNG state (`agent_rng.bit_generator.state`) | **Saved** (`agent_rng`) | Needed so $\varepsilon$-greedy draws after resuming follow the exact same PCG64 stream as an uninterrupted run. |
| Run metadata (`fee`, `seed`, `days_trained`, `alpha`, `half_life`, `epsilon`) | **Saved** | Required to validate `--resume` compatibility, report `evaluate` metadata, and apply saved hyperparameters when omitted on resume. |
| Schema version & integrity hashes (`format_version`, `q_sha256`, `payload_sha256`) | **Saved** | Allows strict rejection of unsupported formats and immediate detection of truncated or tampered files. |
| `ShopParams(order_fixed_cost=fee)`, `legal_mask`, `GAMMA = 0.95` | **Recomputed** | Fixed by the shop definition and `fee`; recomputing avoids redundant storage and ensures consistency with `lab08_core`. |
| Transition model `(P, R)`, `optimum` (value iteration) | **Recomputed** (in `evaluate` / `compare`) | Deterministic from `fee` and takes ~`0.006 s` (measured in `compare --fee 300 --days 3000 --n-seeds 3`, `24,618` backups); saving it would bloat checkpoints and duplicate derived data. |
| Greedy `policy`, exact `score`, `regret = optimum - score` | **Recomputed** (in `evaluate`) | Pure functions of the saved `q`, `fee`, and `GAMMA`; recomputing guarantees the evaluation always reflects the exact current `q`. |

### Why not replay from `(fee, seed, days)`?

Saving only `(fee, seed, days_trained)` and replaying from day 0 would defeat the purpose of checkpointing in two ways:

1. **Quadratic compute cost:** Resuming $K$ times in chunks of $B$ days would execute $\sum_{k=1}^{K} k B = \frac{K(K+1)}{2} B$ environment steps instead of $K B$. In our measured run (`fee=300, seed=0`), training `30,000` days once took `0.864 s`, while a `15,000`-day initial run took `0.549 s` and resuming for `15,000` more days from a `3,671`-byte checkpoint took `0.650 s`—executing only the `15,000` new days and producing the identical `q_sha256` (`2cced44fefcc63b08cc4fdefda0e0987809f4f6cde4b5193df2740b482e28b04`, score `5235.61`, regret `53.82`). `tests/test_training.py::test_resume_does_not_replay_earlier_days` counts `InventoryEnv.step` calls directly and confirms a `50`-day resume after `500` days executes exactly `50` steps.
2. **What breaks replay:** Replay fails completely once experience comes from real daily shop data (not a seeded simulator), breaks if a future NumPy or environment update alters the demand stream or floating-point order between sessions, and forces every `evaluate` call to re-train from scratch instead of reading a small saved table.

---

## 2. Tools and storage

- **Checkpoint format:** Chose **strict RFC 8259 UTF-8 JSON (`allow_nan=False`) with base64-encoded little-endian IEEE-754 `<f8` bytes for `q`**, `"inf"` encoding for `half_life = inf`, an explicit integer `format_version = 1`, dual SHA-256 digests (`q_sha256` and `payload_sha256`), and atomic `tempfile` + `os.replace` writes (`3,671` bytes per checkpoint). *Alternative considered:* `pickle` (or NumPy `.npz`). *Why chosen:* `pickle` executes arbitrary code on load (unsafe on untrusted files) and is opaque across versions; `.npz` requires unzipping to inspect metadata. Strict JSON + IEEE-754 base64 preserves exact `-inf` and float64 bits, round-trips `InventoryEnv.get_state()` natively, is human-inspectable, and detects single-byte corruption.
- **Command line library:** Chose Python's standard-library **`argparse`** with subcommands (`train`, `evaluate`, `compare`) and typed range validators. *Alternative considered:* `click`. *Why chosen:* `argparse` keeps runtime dependencies minimal (`numpy` only), handles required/optional flags cleanly (including distinguishing omitted `--alpha`/`--half-life`/`--epsilon` on `--resume` via `default=None`), and gives clean stderr error reporting without tracebacks.
- **Test tool:** Chose **`pytest` (`9.2.0`)**. *Alternative considered:* standard-library `unittest`. *Why chosen:* `@pytest.mark.parametrize` cleanly covers multi-session boundary splits, invalid CLI flags, and resume mismatches, while `tmp_path` and `monkeypatch` make filesystem isolation and the `InventoryEnv.step` no-replay counter concise and reliable.
- **Dependency pinning:** Chose **`requirements.txt` with exact `==` versions** for all direct and transitive packages (plus `-e .` and `pyproject.toml`), verified on Python 3.12 locally and in Linux CI. *Alternative considered:* `uv` with `uv.lock`. *Why chosen:* `pip` and `venv` are built into Python 3.12 with no extra installer required, while full exact `==` pins still ensure reproducible environments from a fresh clone.
- **CI:** Chose **GitHub Actions** (`.github/workflows/ci.yml`, `ubuntu-latest`, Python `3.12`), running on every `push` and `pull_request`: installs `requirements.txt`, lints with `ruff check .`, runs all 54 `pytest` tests, and runs an end-to-end `train`/`resume`/`evaluate`/`compare` CLI smoke check verifying `q_sha256` equality. *Alternative considered:* local git pre-commit hooks only. *Why chosen:* local hooks are not enforced on a fresh clone and leave no verifiable remote status; GitHub Actions proves clean Linux Python 3.12 installation and passing tests on every commit.

---

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint file (`evaluate` or `--resume`) | Exits non-zero (`1`), prints short `not found` error to stderr, no traceback, does not create `--out`. | `test_checkpoint.py::test_load_missing_file_raises`, `test_cli.py::test_cli_missing_damaged_and_wrong_version_checkpoint_fail_cleanly` |
| Directory passed as checkpoint or `--out` | Exits non-zero (`1`), prints short `directory` error to stderr, no traceback. | `test_checkpoint.py::test_load_directory_raises`, `test_checkpoint.py::test_save_to_directory_fails_cleanly` |
| Empty, truncated, or invalid-UTF-8 checkpoint | Exits non-zero (`1`), prints short `empty` / `truncated` / `UTF-8` error to stderr, no traceback, does not create `--out`. | `test_checkpoint.py::test_load_empty_and_truncated_file_raises`, `test_checkpoint.py::test_load_binary_garbage_raises`, `test_cli.py::test_cli_missing_damaged_and_wrong_version_checkpoint_fail_cleanly` |
| Unsupported `format_version` (e.g. `2` or `999`) | Exits non-zero (`1`), prints `unsupported checkpoint format_version` to stderr, no traceback, does not create `--out`. | `test_checkpoint.py::test_load_unsupported_format_version_raises`, `test_cli.py::test_cli_missing_damaged_and_wrong_version_checkpoint_fail_cleanly` |
| Tampered metadata or corrupted Q-table bytes | `payload_sha256` / `q_sha256` check fails; exits non-zero (`1`), prints integrity error to stderr, no traceback. | `test_checkpoint.py::test_load_tampered_payload_fails_integrity_check` |
| Missing or out-of-range CLI arguments (`--fee < 0`, `--days < 1`, `--seed < 0`, `--alpha` outside `(0, 1]`, `--half-life <= 0` or `nan`/`-inf`, `--epsilon` outside `[0, 1]`, `--n-seeds < 2`) | `argparse` rejects before running; exits non-zero (`2`), prints short argument error to stderr, no traceback, does not create `--out`. | `test_training.py::test_validation_rejects_bad_ranges`, `test_cli.py::test_cli_bad_train_arguments_fail_cleanly_without_writing_out`, `test_cli.py::test_cli_bad_compare_arguments_fail_cleanly` |
| `--resume` mismatch on `--fee`, `--seed`, `--alpha`, `--half-life`, or `--epsilon` | Exits non-zero (`1`), names the mismatched field on stderr, no traceback, does not create or overwrite `--out`. | `test_training.py::test_resume_mismatch_fails_and_does_not_write_out`, `test_cli.py::test_cli_resume_mismatch_fails_cleanly_without_touching_out` |

### One failure the program does not handle

`shoplearn` does **not** coordinate **concurrent processes writing or resuming the same checkpoint file at the same time** (e.g., two parallel `train --resume shop.json --out shop.json` commands). Because `save_checkpoint` writes to a temporary file and atomically calls `os.replace`, neither process will corrupt the JSON bytes, but the slower process will silently overwrite the faster process's update (a lost update). Handling concurrent writers cleanly would require an advisory lockfile (`fcntl.flock` on Unix / `msvcrt.locking` on Windows, or a cross-platform dependency such as `filelock`) acquired before `load_checkpoint` and released after `os.replace`, failing cleanly with a lock-contention error if another session holds the lock.

---

## 4. AI-use declaration

I used Google Antigravity CLI (powered by Gemini) as a coding assistant on this assignment in accordance with the course AI use policy. The assistant opened the Assignment 8 specification in Canvas, created the public template repository `Bekw69/lab-08-AI-course`, set up the Python 3.12 virtual environment and pinned `requirements.txt`, ported my three Lab 07 learning functions into `shoplearn/learners.py`, and implemented the package modules (`shoplearn/errors.py`, `shoplearn/checkpoint.py`, `shoplearn/trainer.py`, `shoplearn/cli.py`, `shoplearn/__main__.py`), the `pytest` suite (`tests/test_learners.py`, `tests/test_checkpoint.py`, `tests/test_training.py`, `tests/test_cli.py`), the GitHub Actions workflow (`.github/workflows/ci.yml`), `README.md`, and this `DESIGN.md`.

All numerical outputs cited in `README.md` and `DESIGN.md` (scores, regrets, `q_sha256`, checkpoint size, timings, and test counts) were produced directly by running `python -m shoplearn` and `pytest` on this repository, and verified on GitHub Actions CI under Python 3.12. I reviewed the implementation, test cases, and git history, and remain responsible for explaining every module, line of code, and design trade-off in oral review.
