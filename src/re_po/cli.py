from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

import transformers

from .config import load_experiment_config
from .train import list_available_methods, run_training


def _cmd_train(args: argparse.Namespace) -> int:
    if args.list_methods:
        print(json.dumps({"methods": list_available_methods()}, ensure_ascii=True))
        return 0

    if not args.config:
        raise SystemExit("--config is required unless --list_methods is used")
    if not args.method:
        raise SystemExit("--method is required unless --list_methods is used")

    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    transformers.utils.logging.set_verbosity_info()
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "info")

    cfg = load_experiment_config(args.config)
    run_training(cfg=cfg, method=args.method.lower(), dry_run=args.dry_run)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="re-po",
        description="RE-PO training CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run DPO/RE-DPO training")
    train_parser.add_argument("--config", required=False, help="Path to yaml config")
    train_parser.add_argument("--method", required=False, help="Method: dpo, re_dpo, or registered extension")
    train_parser.add_argument("--dry_run", action="store_true", help="Run data/config sanity pass only")
    train_parser.add_argument("--list_methods", action="store_true", help="List available built-in and extensions")
    train_parser.set_defaults(func=_cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
