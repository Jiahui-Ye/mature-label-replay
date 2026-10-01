"""Run the main or mechanism suite in separate processes."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["main", "ablations"], default="main")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    available = {p.stem: p for p in (ROOT / "configs" / args.suite).glob("*.json")}
    datasets = args.datasets or sorted(available)
    if set(datasets) - set(available):
        parser.error("Dataset has no configuration in this suite")
    commands = []
    for dataset in datasets:
        config = json.loads(available[dataset].read_text(encoding="utf-8"))
        seeds = args.seeds or config["seeds"]
        if set(seeds) - set(config["seeds"]):
            parser.error("Seed is outside the archived seed set")
        for group in config["execution_groups"]:
            for seed in seeds:
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "mlr.experiment",
                        "--config",
                        str(available[dataset]),
                        "--compact",
                        str(args.data_root / dataset),
                        "--output",
                        str(args.output),
                        "--group",
                        group,
                        "--seed",
                        str(seed),
                        "--device",
                        args.device,
                    ]
                )
    for index, command in enumerate(commands, 1):
        print(f"[{index}/{len(commands)}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
