"""Predeclared edge-BCE-only learning-rate/epoch sweep; historical results remain untouched."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy
import sklearn
import torch
import torch_geometric
from threadpoolctl import threadpool_limits

from data import ROOT, load_graph
from runtime.integrity import initialize_worker, write_json, code_hash
from training import linear_probes, scores
from core import VARIANTS, fit
from models.improvements import landmark_positions
from report_results import generate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    files = [ROOT / "cli.py"] if (ROOT / "cli.py").exists() else []
    for pkg in ("data", "models", "training", "evaluation", "runtime"):
        files += list((ROOT / pkg).rglob("*.py"))
    files += list((ROOT / "scripts").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    return sorted(files + list(HERE.glob("*.py")) + [HERE / "PLAN.md"])

def source_digest():
    digest = hashlib.sha256()
    for p in sources():
        if p.is_file():
            digest.update(str(p.relative_to(ROOT)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()


def verify_reference(reference, dataset, seed, graph_meta, y, masks):
    folder = reference / dataset / f"seed{seed}"
    meta = json.loads((folder / "dataset.json").read_text())
    if meta["graph_sha256"] != graph_meta["graph_sha256"]:
        raise ValueError("Reference graph mismatch")
    with np.load(folder / "evaluation_split.npz") as split:
        np.testing.assert_array_equal(split["labels"], y.numpy())
        for key, mask in masks.items():
            np.testing.assert_array_equal(split[key], mask.numpy())
    return folder


def reuse_bc(config, folder, reference, dataset, seed, y, masks):
    for method in ("icml2023",):
        dest = folder / (method + ".json")
        if config["resume"] and dest.exists():
            if json.loads(dest.read_text())["experiment_id"] != config["experiment_id"]:
                raise ValueError("Incompatible reused result")
            continue
        source = reference / (method + ".json")
        result = json.loads(source.read_text())
        embedding_path = reference / (method + "_embeddings.npz")
        with np.load(embedding_path) as saved:
            embedding = saved["embedding"].copy()
            if embedding.shape != (len(y), 8) or not np.isfinite(embedding).all():
                raise ValueError("Invalid ICML reference embedding")
            probes, predictions = linear_probes(embedding, y, masks)
            if probes != result["probes"]:
                raise ValueError("ICML reference probe replay mismatch")
            for key, value in predictions.items():
                np.testing.assert_array_equal(value, saved[key])
        result.update(experiment_id=config["experiment_id"], reused_reference=True,
                      provenance={"result": str(source), "result_sha256": sha(source),
                                  "embedding": str(embedding_path), "embedding_sha256": sha(embedding_path),
                                  "recomputed_probes_exact": True})
        np.savez_compressed(folder / (method + "_embeddings.npz"), embedding=embedding, **predictions)
        write_json(dest, result)
        print(f"[{dataset} seed={seed}] {method} reference/probes verified", flush=True)


def run_partition(config, device, assignments):
    initialize_worker(config["threads"])
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    failures = []
    with threadpool_limits(limits=config["threads"]):
        for dataset, seed in assignments:
            folder = Path(config["output"]) / dataset / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                graph, y, masks, meta = load_graph(dataset, config["split_seed"])
                write_json(folder / "dataset.json", meta)
                np.savez_compressed(folder / "evaluation_split.npz", labels=y.numpy(),
                                    **{k: v.numpy() for k, v in masks.items()})
                if config["include_reference"]:
                    ref = verify_reference(Path(config["reference"]), dataset, seed, meta, y, masks)
                    reuse_bc(config, folder, ref, dataset, seed, y, masks)
                positions, position_meta = landmark_positions(graph, seed, 500)
                if config["include_reference"]:
                    with np.load(ref / "landmark_positions.npz") as saved:
                        np.testing.assert_array_equal(positions.numpy(), saved["positions"])
                        np.testing.assert_array_equal(position_meta["landmark_nodes"], saved["landmark_nodes"])
                np.savez_compressed(folder / "landmark_positions.npz", positions=positions.numpy(),
                                    landmark_nodes=np.array(position_meta["landmark_nodes"]))
                write_json(folder / "landmark_positions.json", position_meta)
                for variant in config["variants"]:
                    try:
                        paths = [folder / f"{variant}_e{e}.json" for e in config["checkpoints"]]
                        if config["resume"] and all(p.exists() for p in paths):
                            for p in paths:
                                if json.loads(p.read_text())["experiment_id"] != config["experiment_id"]:
                                    raise ValueError("Incompatible experiment resume")
                            continue
                        print(f"[{dataset} seed={seed} {device}] {variant}", flush=True)
                        started = datetime.now(timezone.utc).isoformat()
                        def emit(epoch, embedding, details, state):
                            method = f"{variant}_e{epoch}"
                            path = folder / (method + ".json")
                            if config["resume"] and path.exists():
                                previous = json.loads(path.read_text())
                                if previous["experiment_id"] != config["experiment_id"]:
                                    raise ValueError("Partial replay identity mismatch")
                                with np.load(folder / (method + "_embeddings.npz")) as saved:
                                    np.testing.assert_array_equal(saved["embedding"], embedding)
                                return
                            if variant == "edge_lr002" and epoch == 200 and config["include_reference"]:
                                legacy = ROOT / "outputs/simplification_20260916"
                                if not legacy.exists():
                                    details["historical_replay"] = {"available": False, "reason":
                                        "simplification_20260916 removed in the 2026-09-28 cleanup"}
                                else:
                                    old_folder = verify_reference(legacy, dataset, seed, meta, y, masks)
                                    old_path = old_folder / "edge_only_e200.json"
                                    old = json.loads(old_path.read_text())
                                    with np.load(old_folder / "edge_only_e200_embeddings.npz") as saved:
                                        # CUDA scatter reductions need not be bitwise reproducible.
                                        max_error = float(np.max(np.abs(saved["embedding"] - embedding)))
                                        exact = bool(np.array_equal(saved["embedding"], embedding))
                                    details["historical_replay"] = {
                                        "source": str(old_path), "source_sha256": sha(old_path),
                                        "embedding_max_absolute_error": max_error, "embedding_bitwise_equal": exact,
                                        "old_tuned_val_accuracy": old["probes"]["tuned"]["val"]["accuracy"],
                                        "old_tuned_test_accuracy": old["probes"]["tuned"]["test"]["accuracy"]}
                            start = time.perf_counter()
                            probes, predictions = linear_probes(embedding, y, masks)
                            torch.save(state, path.with_suffix(".pt"))
                            np.savez_compressed(folder / (method + "_embeddings.npz"),
                                                embedding=embedding, **predictions)
                            details["positions"] = position_meta
                            result = {"experiment_id": config["experiment_id"], "dataset": dataset,
                                      "seed": seed, "method": method, "dimension": embedding.shape[1],
                                      "device": device, "graph_sha256": meta["graph_sha256"],
                                      "original_attributes_used": False, "reused_reference": False,
                                      "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                                      "representation_seconds": details["training_seconds"] + position_meta["preprocessing_seconds"],
                                      "probe_and_save_seconds": time.perf_counter() - start,
                                      "details": details, "probes": probes}
                            write_json(path, result)
                            print(f"[{dataset} seed={seed}] {method} saved; "
                                  f"validation_acc={probes['tuned']['val']['accuracy']:.4f}", flush=True)
                        fit(variant, graph, positions, seed, config["checkpoints"], device, emit, config["log_every"])
                    except Exception:
                        failure = {"dataset": dataset, "seed": seed, "variant": variant,
                                   "traceback": traceback.format_exc()}
                        failures.append(failure)
                        write_json(folder / (variant + ".failure.json"), failure)
                        print(failure["traceback"], flush=True)
                    finally:
                        if device.startswith("cuda"):
                            torch.cuda.empty_cache()
            except Exception:
                failure = {"dataset": dataset, "seed": seed, "traceback": traceback.format_exc()}
                failures.append(failure)
                write_json(folder / "partition.failure.json", failure)
                print(failure["traceback"], flush=True)
    return failures


def audit(output):
    config = json.loads((output / "config.json").read_text())
    checked, reference_count = 0, 0
    for ds in config["datasets"]:
        graph, y, masks, graph_meta = load_graph(ds, config["split_seed"])
        for seed in config["seeds"]:
            folder = output / ds / f"seed{seed}"
            for method in config["methods"]:
                result = json.loads((folder / (method + ".json")).read_text())
                if result["experiment_id"] != config["experiment_id"] or result["graph_sha256"] != graph_meta["graph_sha256"]:
                    raise ValueError("Result identity/graph mismatch")
                with np.load(folder / (method + "_embeddings.npz")) as values:
                    z = values["embedding"]
                    if z.shape != (graph.num_nodes, result["dimension"]) or not np.isfinite(z).all():
                        raise ValueError("Invalid output embedding")
                    for probe in ("author", "tuned"):
                        pred = values[probe + "_predictions"]
                        for split in ("val", "test"):
                            npmask = masks[split].numpy()
                            if scores(y.numpy()[npmask], pred[npmask]) != result["probes"][probe][split]:
                                raise ValueError("Stored predictions/scores mismatch")
                    probes, predictions = linear_probes(z, y, masks)
                    if probes != result["probes"]:
                        raise ValueError("Recomputed linear probe mismatch")
                    for k, v in predictions.items():
                        np.testing.assert_array_equal(v, values[k])
                if not result["reused_reference"]:
                    epoch = int(method.rsplit("_e", 1)[1])
                    if result["details"]["epochs"] != epoch or len(result["details"]["history"]) != epoch:
                        raise ValueError("Wrong epoch budget")
                    details = result["details"]
                    if details["positive_walk_pairs_per_epoch"] != 0 or details["pretraining"] != "edge_reconstruction":
                        raise ValueError("Non-edge objective detected")
                    if any(h["loss"] != h["edge_bce"] or "walk_bce" in h for h in details["history"]):
                        raise ValueError("Loss is not pure edge BCE")
                if result["reused_reference"]:
                    reference_count += 1
                    for key in ("result", "embedding"):
                        provenance = result["provenance"]
                        if sha(provenance[key]) != provenance[key + "_sha256"]:
                            raise ValueError("ICML reference changed after verification")
                else:
                    if result["dimension"] != 8:
                        raise ValueError("Wrong embedding dimension")
                    if result["details"]["positive_pair_budget"] != min(config["max_pairs"], graph.edge_index.shape[1] // 2):
                        raise ValueError("Wrong pair budget")
                    if result["details"]["encoder_uses_class_labels"]:
                        raise ValueError("Label supervision detected")
                    if not (folder / (method + ".pt")).exists():
                        raise ValueError("Missing checkpoint")
                checked += 1
            for variant in config["variants"]:
                early = json.loads((folder / f"{variant}_e{config['checkpoints'][0]}.json").read_text())
                late = json.loads((folder / f"{variant}_e{config['checkpoints'][-1]}.json").read_text())
                if early["details"]["history"] != late["details"]["history"][:config["checkpoints"][0]]:
                    raise ValueError("Snapshots not from a common trajectory")
    if source_digest() != config["source_sha256"]:
        raise ValueError("Source changed during experiment")
    result = {"passed": True, "checked_results": checked, "verified_icml_references": reference_count,
              "full_probe_recomputations": checked * 2, "prediction_metric_pairs": checked * 4}
    write_json(output / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/icml_anchor_20260928")
    parser.add_argument("--datasets", nargs="+", choices=["Cora", "CiteSeer", "PubMed", "Photo"],
                        default=["Cora", "CiteSeer", "PubMed", "Photo"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[200, 400])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, default=50000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--no-reference", dest="include_reference", action="store_false")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if min(*args.checkpoints, args.threads, args.log_every) < 1 or args.max_pairs < 2:
        parser.error("Invalid numerical setting")
    if args.max_pairs != 50000:
        parser.error("This predeclared experiment fixes max_pairs=50000")
    for key in ("datasets", "seeds", "variants", "checkpoints", "gpus"):
        if len(getattr(args, key)) != len(set(getattr(args, key))):
            parser.error("Duplicate " + key)
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs") or output == ROOT / "outputs":
        parser.error("Use a dedicated directory under downstream_task/outputs")
    if output == args.reference.resolve():
        parser.error("Cannot overwrite reference")
    output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        log = output / (f"resume_{stamp}.log" if args.resume else "run.log")
        command = [sys.executable, "-u", str(Path(__file__).resolve())] + [a for a in sys.argv[1:] if a != "--detach"]
        environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS=str(args.threads),
                           OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                           PYTHONDONTWRITEBYTECODE="1")
        with log.open("x") as handle:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=environment)
        write_json(output / f"launch_{stamp}.json", {"pid": proc.pid, "log": str(log), "command": command})
        print(f"Detached PID {proc.pid}; log: {log}")
        return
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        args.checkpoints.sort()
        config = vars(args).copy()
        config.update(output=str(output), reference=str(args.reference.resolve()), source_sha256=source_digest(),
                      root_source_sha256=code_hash(), selection_rule="highest_equal_dataset_mean_tuned_validation_accuracy; ties_fewer_epochs_then_variant_name")
        if args.include_reference:
            ref_config = json.loads((args.reference / "config.json").read_text())
            for key in ("split_seed",):
                if config[key] != ref_config[key]:
                    parser.error("ICML reference protocol mismatch: " + key)
            if args.max_pairs != ref_config["max_edges"]:
                parser.error("ICML reference epoch/pair budget mismatch")
            if code_hash() != ref_config["code_sha256"]:
                parser.error("Frozen BC/common source files changed")
        config["methods"] = (["icml2023"] if args.include_reference else []) + [
            f"{v}_e{e}" for v in args.variants for e in args.checkpoints]
        identity = {k: v for k, v in config.items() if k not in
                    ("resume", "detach", "output", "gpus", "threads", "log_every")}
        config["experiment_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = output / "config.json"
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())["experiment_id"] != config["experiment_id"]):
            parser.error("Incompatible existing experiment or missing --resume")
        write_json(manifest, config)
        for p in sources():
            if p.is_file():
                dest = output / "source" / p.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
        shutil.copy2(HERE / "PLAN.md", output / "PLAN.md")
        write_json(output / "environment.json", {
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "torch_geometric": torch_geometric.__version__,
            "devices": [torch.cuda.get_device_name(i) for i in args.gpus] if args.device == "cuda" else [],
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "threads": args.threads})
        devices = [f"cuda:{g}" for g in args.gpus] if args.device == "cuda" else ["cpu"]
        assignments = [[] for _ in devices]
        for i, job in enumerate((d, s) for d in args.datasets for s in args.seeds):
            assignments[i % len(devices)].append(job)
        write_json(output / "assignments.json", dict(zip(devices, assignments)))
        failures = []
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(run_partition, config, device, jobs) for device, jobs in zip(devices, assignments) if jobs]
            for future in as_completed(futures):
                try:
                    failures.extend(future.result())
                except Exception:
                    failures.append({"traceback": traceback.format_exc()})
        write_json(output / "failures.json", failures)
        actual, expected = generate(output)
        audit_result = None
        if not failures and actual == expected:
            with threadpool_limits(limits=args.threads):
                audit_result = audit(output)
        write_json(output / "completion.json", {"completed": actual, "expected": expected,
                   "failure_count": len(failures), "audit_passed": bool(audit_result and audit_result["passed"]),
                   "finished_utc": datetime.now(timezone.utc).isoformat()})
        if failures or actual != expected:
            raise SystemExit("Incomplete experiment; see failures.json")
        print(f"Completed and audited {actual}/{expected}; report: {output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
