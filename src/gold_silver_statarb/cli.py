"""Offline foundation command-line interface."""

import argparse
import hashlib
import json
from dataclasses import asdict
from typing import cast

from gold_silver_statarb import __version__
from gold_silver_statarb.data.synthetic import Scenario, generate_pair


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gold-silver-statarb")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="summarize a synthetic price pair")
    demo.add_argument("--observations", type=int, default=64)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--scenario", choices=["cointegrated", "independent"], default="cointegrated")
    args = parser.parse_args(argv)
    try:
        rows = generate_pair(args.observations, args.seed, cast(Scenario, args.scenario))
    except ValueError as error:
        parser.error(str(error))
    payload = json.dumps([asdict(row) for row in rows], sort_keys=True, separators=(",", ":"))
    result = {
        "data_kind": "synthetic",
        "scenario": args.scenario,
        "seed": args.seed,
        "observations": len(rows),
        "dataset_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "last_gold_silver_ratio": rows[-1].gold / rows[-1].silver,
        "first_timestamp": rows[0].timestamp,
        "last_timestamp": rows[-1].timestamp,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
