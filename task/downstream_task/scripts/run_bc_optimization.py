"""Persistent runner for predeclared B+C optimization and fixed-epoch snapshots."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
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

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import torch
import torch_geometric

from models.bc_optimization import VARIANTS, fit_trajectory
from data import ROOT, DATASETS, load_graph
from models.icml2023 import reconstruct
from models.improvements import landmark_positions
from runtime.integrity import code_hash, initialize_worker, write_json
from run_improvements import check_previous
from training import linear_probes

PROTOCOL = {
    "version": 1, "excluded": ["D", "ICML_outputs", "node_attributes", "encoder_class_labels"],
    "primary_probe": "tuned", "primary_metric": "accuracy", "secondary_metric": "macro_f1",
    "primary_comparison": "each_variant_final_epoch_vs_bc_same_epoch",
    "selection": "highest_equal_dataset_mean_final_epoch_validation_accuracy_among_BC_variants",
    "fixed_hyperparameters": {"reconstruction_weight": 0.1, "reconstruction_nodes": 2048,
                               "vc_weight": 0.05, "vc_std_target": 1.0, "vc_variance_epsilon": 0.0001},
    "original_bc": "unchanged architecture, sampling, optimization; intermediate snapshot must replay round1",
    "skip": "shared32D_position_projection;32->32->8;zero_final_linear;add_to_BC_output",
    "reconstruct": "Linear(8,500) predicts standardized landmark distance vectors;graph_only_targets",
    "vc": "mean_relu(1-std) + sum_offdiagonal_covariance_squared / embedding_dimension",
    "budget": "same edge/walk pairs per epoch; extra auxiliary compute disclosed; no parameter matching",
    "reporting": "all_fixed_snapshots;no_test_based_changes;development_on_previously_seen_datasets",
}


def method_id(variant, epoch):
    return f"{variant}_e{epoch}"


def run_partition(config, device, assignments):
    initialize_worker(config["threads"])
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    failures = []
    with threadpool_limits(limits=config["threads"]):
        for dataset, seed in assignments:
            graph, y, masks, dataset_meta = load_graph(dataset, config["split_seed"])
            folder = Path(config["output"]) / dataset / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "dataset.json", dataset_meta)
            np.savez_compressed(folder / "evaluation_split.npz", labels=y.numpy(),
                                **{key: mask.numpy() for key, mask in masks.items()})
            positions, position_meta = landmark_positions(graph, seed, config["landmarks"])
            np.savez_compressed(folder / "landmark_positions.npz", positions=positions.numpy(),
                                landmark_nodes=np.array(position_meta["landmark_nodes"]))
            write_json(folder / "landmark_positions.json", position_meta)

            def save_result(method, embedding, details, state, started, representation_seconds):
                result_path = folder / f"{method}.json"
                if config["resume"] and result_path.exists():
                    check_previous(result_path, config["experiment_id"])
                    with np.load(folder / f"{method}_embeddings.npz") as previous:
                        if not np.array_equal(previous["embedding"], embedding):
                            raise ValueError(f"Partial-trajectory replay mismatch: {result_path}")
                    return
                probe_start = time.perf_counter()
                probes, predictions = linear_probes(embedding, y, masks)
                if state is not None:
                    torch.save(state, result_path.with_suffix(".pt"))
                np.savez_compressed(folder / f"{method}_embeddings.npz", embedding=embedding, **predictions)
                write_json(result_path, {
                    "experiment_id": config["experiment_id"], "dataset": dataset, "seed": seed,
                    "method": method, "dimension": embedding.shape[1], "device": device,
                    "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "representation_seconds": representation_seconds,
                    "probe_and_save_seconds": time.perf_counter() - probe_start,
                    "graph_sha256": dataset_meta["graph_sha256"], "original_attributes_used": False,
                    "details": details, "probes": probes,
                })
                print(f"[{dataset} seed={seed}] {method} done: "
                      f"val_acc={probes['tuned']['val']['accuracy']:.4f}", flush=True)

            for variant in ("icml2023", *config["variants"]):
                names = ["icml2023"] if variant == "icml2023" else [
                    method_id(variant, e) for e in config["checkpoints"]]
                try:
                    if config["resume"] and all((folder / f"{m}.json").exists() for m in names):
                        for method in names:
                            check_previous(folder / f"{method}.json", config["experiment_id"])
                        continue
                    print(f"[{dataset} seed={seed} {device}] {variant}", flush=True)
                    started = datetime.now(timezone.utc).isoformat()
                    if variant == "icml2023":
                        start = time.perf_counter()
                        embedding, details = reconstruct(graph, seed, config["dim"], config["landmarks"])
                        save_result(variant, embedding, details, None, started, time.perf_counter() - start)
                    else:
                        def emit(epoch, embedding, details, state):
                            details["positions"] = position_meta
                            save_result(method_id(variant, epoch), embedding, details, state, started,
                                        details["training_seconds"] + position_meta["preprocessing_seconds"])
                        fit_trajectory(variant, graph, positions, seed, config["dim"], config["checkpoints"],
                                       config["lr"], config["max_edges"], device, emit, config["log_every"])
                    failure_file = folder / f"{variant}.failure.json"
                    if failure_file.exists():
                        failure_file.unlink()
                except Exception:
                    failure = {"dataset": dataset, "seed": seed, "variant": variant,
                               "device": device, "traceback": traceback.format_exc()}
                    failures.append(failure)
                    write_json(folder / f"{variant}.failure.json", failure)
                    print(failure["traceback"], flush=True)
                finally:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["Cora", "CiteSeer", "PubMed", "Photo"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--landmarks", type=int, default=500)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[100, 200])
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--max-edges", type=int, default=50000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if min(*args.checkpoints, args.threads, args.landmarks, args.dim, args.log_every) < 1 or args.max_edges < 2:
        parser.error("Invalid positive numerical setting")
    for key in ("datasets", "variants", "seeds", "gpus", "checkpoints"):
        values = getattr(args, key)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate {key}")
    args.checkpoints.sort()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        parser.error("Output must stay inside downstream_task/outputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        log = output / (f"resume_{stamp}.log" if args.resume else "run.log")
        with log.open("x") as handle:
            command = [sys.executable, "-u", str(Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"]
            environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS=str(args.threads),
                               OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                               PYTHONDONTWRITEBYTECODE="1")
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
        write_json(output / (f"resume_launch_{stamp}.json" if args.resume else "launch.json"),
                   {"pid": process.pid, "log": str(log), "command": command,
                    "started_utc": datetime.now(timezone.utc).isoformat()})
        print(f"Detached PID {process.pid}; log: {log}")
        return
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        config = vars(args).copy()
        config.update(output=str(output), code_sha256=code_hash(), bc_optimization_protocol=PROTOCOL,
                      methods=["icml2023"] + [method_id(v, e) for v in args.variants for e in args.checkpoints])
        identity = {k: v for k, v in config.items() if k not in
                    ("resume", "detach", "output", "gpus", "threads", "log_every")}
        config["experiment_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = output / "config.json"
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())["experiment_id"] != config["experiment_id"]):
            parser.error("Existing config incompatible, or --resume required")
        write_json(manifest, config)
        snapshot = output / "source"
        snapshot.mkdir(exist_ok=True)
        for source in sorted(ROOT.glob("*.py")):
            shutil.copy2(source, snapshot / source.name)
        shutil.copy2(ROOT / "BC_OPTIMIZATION_PLAN.md", output / "BC_OPTIMIZATION_PLAN.md")
        write_json(output / "environment.json", {
            "python": platform.python_version(), "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "device": args.device, "gpus": args.gpus if args.device == "cuda" else [],
            "cuda_devices": [torch.cuda.get_device_name(i) for i in args.gpus] if args.device == "cuda" else [],
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "threads": args.threads,
        })
        with threadpool_limits(limits=args.threads):
            sizes = {name: load_graph(name, args.split_seed)[0].edge_index.shape[1] for name in args.datasets}
        devices = [f"cuda:{i}" for i in args.gpus] if args.device == "cuda" else ["cpu"]
        # Largest graphs first, deterministic greedy distribution. Include a
        # per-job overhead so small graphs are not concentrated on one GPU.
        jobs = sorted([(d, s) for d in args.datasets for s in args.seeds], key=lambda job: -sizes[job[0]])
        assignments, loads = [[] for _ in devices], [0 for _ in devices]
        for job in jobs:
            i = min(range(len(devices)), key=loads.__getitem__)
            assignments[i].append(job)
            loads[i] += sizes[job[0]] + 50000
        write_json(output / "assignments.json", dict(zip(devices, assignments)))
        failures = []
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=mp.get_context("spawn")) as pool:
            pending = [pool.submit(run_partition, config, dev, jobs) for dev, jobs in zip(devices, assignments)]
            for future in as_completed(pending):
                try:
                    failures.extend(future.result())
                except Exception:
                    failures.append({"traceback": traceback.format_exc()})
        write_json(output / "failures.json", failures)
        from report_bc_optimization import generate_report
        actual, expected = generate_report(output)
        write_json(output / "completion.json", {"finished_utc": datetime.now(timezone.utc).isoformat(),
                                                "failure_count": len(failures), "completed": actual, "expected": expected})
        if failures or actual != expected:
            raise SystemExit(f"Incomplete: {actual}/{expected}; {len(failures)} failures")
        print(f"Completed. Report: {output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
