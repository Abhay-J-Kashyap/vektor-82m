"""Command-line entry point: `python -m embedder <stage> --config <yaml> [--set key=value ...]`."""

from __future__ import annotations

import argparse
import sys
from typing import Callable

from embedder.config import apply_overrides, load_config

STAGES = ["prepare-data", "pretrain", "export", "contrastive", "evaluate", "memory-eval", "release"]

def _prepare_data(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.data import prepare_data

    prepare_data(cfg)
    return 0


def _pretrain(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.pretrain import train

    train(cfg)
    return 0


def _export(cfg: dict, args: argparse.Namespace) -> int:
    from pathlib import Path

    from embedder.checkpoint import load_latest_checkpoint
    from embedder.convert import export_hf, load_checkpoint_model

    src = Path(args.checkpoint)
    if src.is_dir():
        ck = load_latest_checkpoint(src)
        if ck is None:
            raise FileNotFoundError(f"no readable checkpoint in {src}")
        src = Path(ck["path"])
    export_hf(load_checkpoint_model(src), Path(args.out))
    print(f"exported {src.name} -> {args.out}")
    return 0


def _contrastive(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.contrastive import train_contrastive

    train_contrastive(cfg)
    return 0


def _evaluate(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.evaluate import evaluate_from_config

    only = args.only.split(",") if args.only else None
    evaluate_from_config(cfg, only=only, table_only=args.table)
    return 0


def _memory_eval(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.memory_eval import memory_eval_from_config

    memory_eval_from_config(cfg)
    return 0


def _release(cfg: dict, args: argparse.Namespace) -> int:
    from embedder.release import release_from_config

    release_from_config(cfg)
    return 0


# Stage name -> handler(cfg, args) -> int. Filled in as stages are implemented.
HANDLERS: dict[str, Callable[[dict, argparse.Namespace], int]] = {
    "prepare-data": _prepare_data,
    "pretrain": _pretrain,
    "export": _export,
    "contrastive": _contrastive,
    "evaluate": _evaluate,
    "memory-eval": _memory_eval,
    "release": _release,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="embedder", description="Text embedding model pipeline.")
    sub = p.add_subparsers(dest="stage", required=True, metavar="{" + ",".join(STAGES) + "}")
    for stage in STAGES:
        sp = sub.add_parser(stage)
        sp.add_argument("--config", help="YAML config file")
        sp.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value (dotted key, YAML value); repeatable")
        if stage == "export":
            sp.add_argument("--checkpoint", help="pretraining checkpoint (.pt) or checkpoint directory")
            sp.add_argument("--out", help="output directory for the Hugging Face model")
        if stage == "evaluate":
            sp.add_argument("--only", help="comma-separated model names from the config")
            sp.add_argument("--table", action="store_true", help="only build the results table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else {}
    cfg = apply_overrides(cfg, args.sets)
    handler = HANDLERS.get(args.stage)
    if handler is None:
        print(f"{args.stage}: not implemented yet", file=sys.stderr)
        return 2
    return handler(cfg, args)
