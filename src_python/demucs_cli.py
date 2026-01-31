from __future__ import annotations

import argparse
import random
import sys
from typing import List

import numpy as np
import torch
from demucs.separate import main as demucs_main


def parse_args(argv: List[str]) -> tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description="Demucs CLI wrapper with deterministic seeding."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--shifts",
        type=int,
        default=None,
        help="Override demucs --shifts value.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="Override demucs --overlap value.",
    )
    args, rest = parser.parse_known_args(argv)
    return args, rest


def inject_flag(rest: List[str], flag: str, value: str) -> List[str]:
    if flag in rest:
        return rest
    return [flag, value] + rest


def main() -> None:
    args, rest = parse_args(sys.argv[1:])

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if args.shifts is not None:
        rest = inject_flag(rest, "--shifts", str(args.shifts))
    if args.overlap is not None:
        rest = inject_flag(rest, "--overlap", str(args.overlap))

    demucs_main(rest)


if __name__ == "__main__":
    main()
