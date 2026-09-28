"""Thin command dispatcher for the downstream node-classification task.

Every subcommand forwards to the existing, protocol-owning entry points via
subprocess; no training, audit or reporting logic lives here.

Usage (from the repository root):
    python task/downstream_task/cli.py verify   --output <dir> [options]      # verification round
    python task/downstream_task/cli.py chain    --tag <tag> [--gpu 0]         # three-stage retrain chain
    python task/downstream_task/cli.py anchor   --output <dir>                # regenerate the deterministic ICML anchor
    python task/downstream_task/cli.py report   <batch-dir>                   # rebuild a report only
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def forward(script, extra):
    command = [sys.executable, "-u", str(script)] + extra
    return subprocess.run(command).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="attribute-free verification round (scripts/run_verification.py)")
    verify.add_argument("rest", nargs=argparse.REMAINDER)

    chain = sub.add_parser("chain", help="GeoAnD -> baselines -> PGNN retrain chain (as in reproduction/run_core.sh)")
    chain.add_argument("--tag", required=True)
    chain.add_argument("--gpu", default="0")
    chain.add_argument("--datasets", nargs="+", default=["Cora", "CiteSeer", "PubMed", "Photo"])
    chain.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    chain.add_argument("--checkpoints", nargs="+", type=int, default=[400])

    anchor = sub.add_parser("anchor", help="regenerate the deterministic ICML reference anchor")
    anchor.add_argument("rest", nargs=argparse.REMAINDER)

    report = sub.add_parser("report", help="rebuild a verification-round report")
    report.add_argument("batch")

    args = parser.parse_args()
    if args.command == "verify":
        raise SystemExit(forward(HERE / "scripts/run_verification.py", args.rest))
    if args.command == "anchor":
        raise SystemExit(forward(HERE / "scripts/make_icml_anchor.py", args.rest))
    if args.command == "report":
        raise SystemExit(forward(HERE / "scripts/report.py", [args.batch]))
    outputs = HERE / "outputs"
    stages = [
        ("core_geoand_" + args.tag, "edge_bce_tuning", ["--variants", "edge_lr004"], None),
        ("core_baselines_" + args.tag, "baselines_bce400", [], "core_geoand_" + args.tag),
        ("core_downstream_" + args.tag, "pgnn_bce400", ["--variants", "pgnn_native_edge"], "core_baselines_" + args.tag),
    ]
    for name, runner, extra, reference in stages:
        command = [sys.executable, "-u", str(HERE / runner / "run_experiment.py"),
                   "--output", str(outputs / name),
                   "--datasets", *args.datasets, "--seeds", *[str(s) for s in args.seeds],
                   "--checkpoints", *[str(c) for c in args.checkpoints],
                   "--gpus", args.gpu, *extra]
        if reference:
            command += ["--reference", str(outputs / reference)]
        print(">>", " ".join(command), flush=True)
        if subprocess.run(command).returncode:
            raise SystemExit(f"stage {runner} failed")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
