"""Run the approved A/B/C/BC experiment with persistent logs and resumable fits."""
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

from data import ROOT, DATASETS, load_graph
from models.icml2023 import reconstruct
from models.improvements import VARIANTS, POSITIONAL, landmark_positions, fit_variant
from runtime.integrity import code_hash, initialize_worker, write_json
from training import fit_encoder, linear_probes

REFERENCES = ("icml2023", "ours", "ours_uniform3", "sage", "gat")
PROTOCOL = {
    "version": 1, "approved_groups": ["A", "B", "C", "B+C"], "excluded_groups": ["D"],
    "primary_probe": "tuned", "primary_metric": "accuracy", "secondary_metric": "macro_f1",
    "encoder_selection": "fixed_final_epoch_no_label_based_selection", "hyperparameter_search": "none_in_round1",
    "A": "log1p_global_counts; 3x128 residual SAGE; LayerNorm message; exp(0.5*tanh(gate)); residual_step=0.1",
    "B": "500 same-seed ICML landmarks; log1p graph distance zscore; learned32D projection; legacy128/128/64 two gates",
    "C": "legacy Ours; edge and 2/4/8-step walk objectives; separate identity-initialized walk decoder",
    "BC": "B encoder with C objective",
    "controls": ["same_positions_plain_SAGE", "same_positions_MLP", "same_positions_plain_SAGE_with_walk"],
    "pair_budget": "min(50000, undirected_edges) positives per epoch; joint splits half edge/half walk; equal negatives",
    "input_scope": "transductive graph only; no attributes/coordinates/class labels in encoders",
    "timing": "shared GPUs; count position preprocessing per positional model even when cached",
    "reporting": "All preregistered groups reported; no test-based tuning or winner-only reporting",
}


def check_previous(result_path, identity):
    previous = json.loads(result_path.read_text())
    if previous["experiment_id"] != identity:
        raise ValueError(f"Incompatible result: {result_path}")
    embedding = result_path.with_name(result_path.stem + "_embeddings.npz")
    if not embedding.exists():
        raise ValueError(f"Missing embedding: {embedding}")
    if previous["method"] != "icml2023" and not result_path.with_suffix(".pt").exists():
        raise ValueError(f"Missing checkpoint: {result_path}")
    return previous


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
            positions = position_meta = None
            for method in config["methods"]:
                result_path = folder / f"{method}.json"
                if result_path.exists() and config["resume"]:
                    check_previous(result_path, config["experiment_id"])
                    continue
                print(f"[{dataset} seed={seed} {device}] {method}", flush=True)
                started = datetime.now(timezone.utc).isoformat()
                try:
                    preprocessing = 0.0
                    if method in POSITIONAL:
                        if positions is None:
                            positions, position_meta = landmark_positions(graph, seed, config["landmarks"])
                            np.savez_compressed(folder / "landmark_positions.npz", positions=positions.numpy(),
                                                landmark_nodes=np.array(position_meta["landmark_nodes"]))
                            write_json(folder / "landmark_positions.json", position_meta)
                        preprocessing = position_meta["preprocessing_seconds"]
                    start = time.perf_counter()
                    if method == "icml2023":
                        embedding, details = reconstruct(graph, seed, config["dim"], config["landmarks"])
                    elif method in REFERENCES:
                        embedding, details, state = fit_encoder(
                            method, graph, seed, config["dim"], config["epochs"], config["lr"],
                            config["max_edges"], device, config["log_every"])
                        torch.save(state, result_path.with_suffix(".pt"))
                    else:
                        embedding, details, state = fit_variant(
                            method, graph, seed, config["dim"], config["epochs"], config["lr"],
                            config["max_edges"], device, positions if method in POSITIONAL else None,
                            config["log_every"])
                        torch.save(state, result_path.with_suffix(".pt"))
                        if method in POSITIONAL:
                            details["positions"] = position_meta
                    representation_seconds = time.perf_counter() - start + preprocessing
                    probes, predictions = linear_probes(embedding, y, masks)
                    np.savez_compressed(folder / f"{method}_embeddings.npz", embedding=embedding, **predictions)
                    write_json(result_path, {
                        "experiment_id": config["experiment_id"], "dataset": dataset, "seed": seed,
                        "method": method, "dimension": embedding.shape[1], "device": device,
                        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                        "representation_seconds": representation_seconds,
                        "total_seconds": time.perf_counter() - start + preprocessing,
                        "graph_sha256": dataset_meta["graph_sha256"], "original_attributes_used": False,
                        "details": details, "probes": probes,
                    })
                    # Keep test scores in final artifacts; live output reports only validation.
                    print(f"[{dataset} seed={seed}] {method} done: "
                          f"val_acc={probes['tuned']['val']['accuracy']:.4f}", flush=True)
                except Exception:
                    failure = {"dataset": dataset, "seed": seed, "method": method,
                               "device": device, "traceback": traceback.format_exc()}
                    failures.append(failure)
                    write_json(folder / f"{method}.failure.json", failure)
                    print(failure["traceback"], flush=True)
                finally:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["Cora", "CiteSeer", "PubMed", "Photo"])
    parser.add_argument("--methods", nargs="+", choices=REFERENCES + VARIANTS, default=list(REFERENCES + VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--landmarks", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--max-edges", type=int, default=50000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.landmarks, args.dim, args.log_every) < 1 or args.max_edges < 2:
        parser.error("Invalid positive numerical setting")
    for key in ("datasets", "methods", "seeds", "gpus"):
        values = getattr(args, key)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate {key}")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        parser.error("Output must stay inside downstream_task/outputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        log = output / ("resume.log" if args.resume else "run.log")
        with log.open("x") as handle:
            command = [sys.executable, "-u", str(Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"]
            environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS=str(args.threads),
                               OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                               PYTHONDONTWRITEBYTECODE="1")
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
        write_json(output / ("resume_launch.json" if args.resume else "launch.json"),
                   {"pid": process.pid, "log": str(log), "command": command,
                    "started_utc": datetime.now(timezone.utc).isoformat()})
        print(f"Detached PID {process.pid}; log: {log}")
        return
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        config = vars(args).copy()
        config.update(output=str(output), code_sha256=code_hash(), improvement_protocol=PROTOCOL)
        identity = {k: v for k, v in config.items() if k not in
                    ("resume", "detach", "output", "gpus", "threads", "log_every")}
        config["experiment_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = output / "config.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())["experiment_id"] != config["experiment_id"]:
                parser.error("Existing config incompatible, or --resume required")
        write_json(manifest, config)
        snapshot = output / "source"
        snapshot.mkdir(exist_ok=True)
        for source in sorted(ROOT.glob("*.py")):
            shutil.copy2(source, snapshot / source.name)
        shutil.copy2(ROOT / "IMPROVEMENT_PLAN.md", output / "IMPROVEMENT_PLAN.md")
        write_json(output / "environment.json", {
            "python": platform.python_version(), "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "device": args.device, "gpus": args.gpus if args.device == "cuda" else [],
            "cuda_devices": [torch.cuda.get_device_name(i) for i in args.gpus] if args.device == "cuda" else [],
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "threads": args.threads,
        })
        with threadpool_limits(limits=args.threads):
            for name in args.datasets:
                load_graph(name, args.split_seed)
        devices = [f"cuda:{i}" for i in args.gpus] if args.device == "cuda" else ["cpu"]
        jobs = [(d, s) for d in args.datasets for s in args.seeds]
        failures = []
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=mp.get_context("spawn")) as pool:
            pending = [pool.submit(run_partition, config, dev, jobs[i::len(devices)]) for i, dev in enumerate(devices)]
            for future in as_completed(pending):
                try:
                    failures.extend(future.result())
                except Exception:
                    failures.append({"traceback": traceback.format_exc()})
        write_json(output / "failures.json", failures)
        from report import generate_report
        generate_report(output)
        write_json(output / "completion.json", {"finished_utc": datetime.now(timezone.utc).isoformat(),
                                                "failure_count": len(failures)})
        if failures:
            raise SystemExit(f"{len(failures)} failures; inspect failures.json")
        print(f"Completed. Report: {output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
