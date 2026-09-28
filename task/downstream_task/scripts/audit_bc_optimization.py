"""Read-only BC round2 artifact audit; --save writes only this run's audit.json."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest_sources(directory):
    h = hashlib.sha256()
    for p in sorted(directory.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def same_npz(left, right):
    with np.load(left) as a, np.load(right) as b:
        return set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)


def audit(run, reference, partial=False):
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    counts = Counter()
    issues = []

    def check(condition, message):
        if not condition:
            issues.append(message)

    check(digest_sources(run / "source") == cfg["code_sha256"], "source snapshot hash differs")
    counts["source_snapshot_hash"] += 1
    results = {}
    for p in sorted(run.glob("*/seed*/*.json")):
        a = json.loads(p.read_text())
        if "probes" in a:
            results[a["dataset"], a["seed"], a["method"]] = (a, p)
    expected = len(cfg["datasets"]) * len(cfg["seeds"]) * len(cfg["methods"])
    expected_keys = {(ds, seed, method) for ds in cfg["datasets"] for seed in cfg["seeds"] for method in cfg["methods"]}
    check(set(results).issubset(expected_keys), "unexpected result keys")
    if not partial:
        check(set(results) == expected_keys, "missing expected result keys")
        check((run / "completion.json").exists(), "completion.json missing")
        if (run / "completion.json").exists():
            done = json.loads((run / "completion.json").read_text())
            check(done["failure_count"] == 0 and done["completed"] == done["expected"] == expected,
                  "completion counts / failure count disagree")
    check(not list(run.glob("*/seed*/*.failure.json")), "failure artifacts present")
    positions = {}
    splits = {}
    graphmeta = {}
    for ds, seed, method in results:
        if (ds, seed) in splits:
            continue
        folder = run / ds / f"seed{seed}"
        with np.load(folder / "evaluation_split.npz") as data:
            splits[ds, seed] = {k: data[k] for k in data.files}
        old_split = reference / ds / f"seed{seed}" / "evaluation_split.npz"
        check(same_npz(folder / "evaluation_split.npz", old_split), f"split mismatch {ds}/{seed}")
        counts["identical_splits"] += 1
        graphmeta[ds, seed] = json.loads((folder / "dataset.json").read_text())
        with np.load(folder / "landmark_positions.npz") as data:
            p = data["positions"]
            anchors = data["landmark_nodes"]
            expected_anchors = np.random.RandomState(seed).choice(len(p), min(len(p), cfg["landmarks"]), replace=False)
            check(np.array_equal(anchors, expected_anchors), f"anchor RNG mismatch {ds}/{seed}")
            check(np.isfinite(p).all(), f"nonfinite positions {ds}/{seed}")
            positions[ds, seed] = hashlib.sha256(p.tobytes()).hexdigest()
        check(same_npz(folder / "landmark_positions.npz", reference / ds / f"seed{seed}" / "landmark_positions.npz"),
              f"round1 position cache mismatch {ds}/{seed}")
        counts["identical_position_caches"] += 1
    for (ds, seed, method), (a, path) in results.items():
        tag = f"{ds}/{seed}/{method}"
        check(a["experiment_id"] == cfg["experiment_id"], f"identity mismatch {tag}")
        check(a["graph_sha256"] == graphmeta[ds, seed]["graph_sha256"], f"graph hash mismatch {tag}")
        check(not a["original_attributes_used"] and not a["details"]["encoder_uses_class_labels"], f"input flags {tag}")
        embedding_path = path.with_name(path.stem + "_embeddings.npz")
        with np.load(embedding_path) as data:
            z = data["embedding"]
            check(z.shape == (graphmeta[ds, seed]["nodes"], cfg["dim"]) and np.isfinite(z).all(), f"embedding {tag}")
            counts["finite_8D_embeddings"] += 1
            split = splits[ds, seed]
            for probe in ("author", "tuned"):
                for part in ("val", "test"):
                    y, pred = split["labels"][split[part]], data[probe + "_predictions"][split[part]]
                    check(a["probes"][probe][part]["accuracy"] == accuracy_score(y, pred), f"accuracy {tag}/{probe}/{part}")
                    check(a["probes"][probe][part]["macro_f1"] == f1_score(y, pred, average="macro", zero_division=0),
                          f"macro_f1 {tag}/{probe}/{part}")
                    counts["prediction_metric_pairs"] += 1
        details = a["details"]
        if method != "icml2023":
            budget = min(cfg["max_edges"], graphmeta[ds, seed]["undirected_edges"])
            check(details["positive_pair_budget"] == budget and details["positive_edges_per_epoch"] == budget // 2
                  and details["positive_walk_pairs_per_epoch"] == budget - budget // 2, f"pair budget {tag}")
            check(len(details["history"]) == details["epochs"] == int(method.rsplit("_e", 1)[1]), f"epochs {tag}")
            check(details["positions"]["position_sha256"] == positions[ds, seed], f"position hash {tag}")
            check(path.with_suffix(".pt").exists(), f"missing checkpoint {tag}")
            counts["learning_checkpoint_protocol"] += 1
            epoch = details["epochs"]
            first = min(cfg["checkpoints"])
            if epoch != first:
                earlier_key = (ds, seed, f"{details['variant']}_e{first}")
                check(earlier_key in results, f"missing earlier checkpoint {tag}")
                if earlier_key in results:
                    check(details["history"][:first] == results[earlier_key][0]["details"]["history"],
                          f"trajectory loss prefix {tag}")
                    counts["same_trajectory_prefixes"] += 1
        if method not in ("icml2023", "bc_e100"):
            continue
        old_method = "bc_landmark_walk" if method == "bc_e100" else method
        old_path = reference / ds / f"seed{seed}" / f"{old_method}.json"
        old = json.loads(old_path.read_text())
        check(a["probes"] == old["probes"], f"round1 metrics {tag}")
        check(same_npz(embedding_path, old_path.with_name(old_path.stem + "_embeddings.npz")), f"round1 arrays {tag}")
        counts["identical_round1_metrics_and_arrays"] += 1
        if method == "bc_e100":
            state = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
            old_state = torch.load(old_path.with_suffix(".pt"), map_location="cpu", weights_only=True)
            check(state.keys() == old_state.keys() and all(torch.equal(state[k], old_state[k]) for k in state),
                  f"round1 weights {tag}")
            check(details["history"] == old["details"]["history"], f"round1 loss history {tag}")
            counts["identical_round1_weights_and_history"] += 1
    return {"audited_utc": datetime.now(timezone.utc).isoformat(), "run": str(run), "reference": str(reference),
            "experiment_id": cfg["experiment_id"], "partial": partial, "completed": len(results), "expected": expected,
            "counts": dict(counts), "issues": issues, "passed": not issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/abc_round1_20260915")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "outputs"):
        parser.error("Run must be under downstream_task/outputs")
    result = audit(run, args.reference.resolve(), args.partial)
    print(json.dumps(result, indent=2))
    if args.save:
        (run / ("audit_partial.json" if args.partial else "audit.json")).write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
