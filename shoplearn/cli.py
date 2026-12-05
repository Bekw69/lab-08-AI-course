"""Command-line interface for ``python -m shoplearn``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from shoplearn.errors import ShoplearnError, ValidationError
from shoplearn.trainer import (
    compare_routes,
    evaluate_checkpoint,
    train_session,
    validate_alpha,
    validate_epsilon,
    validate_half_life,
)


def _int_with_min(minimum: int, label: str):
    def _parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{label} must be an integer, got {raw!r}") from exc
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{label} must be >= {minimum}, got {value}")
        return value

    return _parse


def _parse_alpha(raw: str) -> float:
    try:
        return validate_alpha(float(raw))
    except (ValueError, ValidationError) as exc:
        raise argparse.ArgumentTypeError(f"alpha must be in (0, 1], got {raw!r}") from exc


def _parse_half_life(raw: str) -> float:
    try:
        return validate_half_life(float(raw))
    except (ValueError, ValidationError) as exc:
        raise argparse.ArgumentTypeError(f"half-life must be > 0 or inf, got {raw!r}") from exc


def _parse_epsilon(raw: str) -> float:
    try:
        return validate_epsilon(float(raw))
    except (ValueError, ValidationError) as exc:
        raise argparse.ArgumentTypeError(f"epsilon must be in [0, 1], got {raw!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with ``train``, ``evaluate``, and ``compare`` subcommands."""
    parser = argparse.ArgumentParser(
        prog="shoplearn",
        description="Resumable reinforcement-learning CLI for the inventory shop (gamma = 0.95).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser(
        "train",
        help="Train tabular Q-learning (optionally resuming from a checkpoint) and save state.",
    )
    train_p.add_argument(
        "--fee",
        type=_int_with_min(0, "--fee"),
        required=True,
        help="Delivery fee (order_fixed_cost), integer >= 0.",
    )
    train_p.add_argument(
        "--days",
        type=_int_with_min(1, "--days"),
        required=True,
        help="Number of new days to train in this session, integer >= 1.",
    )
    train_p.add_argument(
        "--seed",
        type=_int_with_min(0, "--seed"),
        required=True,
        help="Random seed, integer >= 0.",
    )
    train_p.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="Destination path for the saved checkpoint.",
    )
    train_p.add_argument(
        "--resume",
        default=None,
        metavar="FILE",
        help="Existing checkpoint to resume from (must match --fee and --seed).",
    )
    train_p.add_argument(
        "--alpha",
        type=_parse_alpha,
        default=None,
        help="Initial step size in (0, 1] (default 0.5; optional on --resume).",
    )
    train_p.add_argument(
        "--half-life",
        dest="half_life",
        type=_parse_half_life,
        default=None,
        help="Step-size half-life > 0 or 'inf' (default 50; optional on --resume).",
    )
    train_p.add_argument(
        "--epsilon",
        type=_parse_epsilon,
        default=None,
        help="Exploration probability in [0, 1] (default 0.2; optional on --resume).",
    )

    eval_p = subparsers.add_parser(
        "evaluate",
        help="Evaluate a saved checkpoint and print one JSON report to stdout.",
    )
    eval_p.add_argument("file", metavar="FILE", help="Path to a saved checkpoint.")

    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare order-up-to sweep, value iteration, and Q-learning; print one JSON object.",
    )
    cmp_p.add_argument(
        "--fee",
        type=_int_with_min(0, "--fee"),
        required=True,
        help="Delivery fee (order_fixed_cost), integer >= 0.",
    )
    cmp_p.add_argument(
        "--days",
        type=_int_with_min(1, "--days"),
        required=True,
        help="Q-learning training budget in days, integer >= 1.",
    )
    cmp_p.add_argument(
        "--n-seeds",
        dest="n_seeds",
        type=_int_with_min(2, "--n-seeds"),
        required=True,
        help="Number of seeds (0..K-1) for stochastic routes, integer >= 2.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code (0 on success, non-zero on failure)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    try:
        if args.command == "train":
            ckpt = train_session(
                fee=args.fee,
                days=args.days,
                seed=args.seed,
                out_path=args.out,
                resume_path=args.resume,
                alpha=args.alpha,
                half_life=args.half_life,
                epsilon=args.epsilon,
            )
            print(
                f"saved checkpoint '{args.out}' "
                f"(fee={ckpt.fee}, seed={ckpt.seed}, days_trained={ckpt.days_trained})"
            )
            return 0

        if args.command == "evaluate":
            report = evaluate_checkpoint(args.file)
            print(json.dumps(report, allow_nan=False))
            return 0

        if args.command == "compare":
            summary = compare_routes(fee=args.fee, days=args.days, n_seeds=args.n_seeds)
            print(json.dumps(summary, allow_nan=False))
            return 0
    except ShoplearnError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1

    print(f"shoplearn: error: unknown command '{args.command}'", file=sys.stderr)
    return 2
