"""Run reproducible attribute-free frozen-embedding comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import time
import traceback

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import torch
import torch_geometric

from data import DATASETS, ROOT, load_graph, paper_inputs
from icml2023 import reconstruct
from models import METHODS
from training import fit_encoder, linear_probes


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def code_hash():
    h = hashlib.sha256()
    for path in sorted(ROOT.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def initialize_worker(threads):
    # PyTorch allows inter-op thread configuration only once per process.
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_one(config, dataset, seed):
    with threadpool_limits(limits=config["threads"]):
        graph, y, masks, dataset_meta = load_graph(dataset, config["split_seed"])
        run_dir = Path(config["output"]) / dataset / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "dataset.json", dataset_meta)
        np.savez_compressed(run_dir / "evaluation_split.npz", labels=y.numpy(),
                            **{key: value.numpy() for key, value in masks.items()})
        completed = []
        for method in config["methods"]:
            result_path = run_dir / f"{method}.json"
            if result_path.exists() and config["resume"]:
                previous = json.loads(result_path.read_text())
                if previous["experiment_id"] != config["experiment_id"]:
                    raise ValueError("Refusing to resume incompatible experiment")
                completed.append(previous)
                continue
            print(f"[{dataset} seed={seed}] {method}", flush=True)
            start = time.perf_counter()
            if method == "icml2023":
                embedding, details = reconstruct(graph, seed, config["dim"], config["landmarks"])
            elif method == "paper_input_lr":
                embedding = paper_inputs(graph, seed, config["landmarks"]).numpy()
                details = {"method": method, "trainable_parameters": 0, "encoder_uses_class_labels": False}
            elif method == "structural_lr":
                embedding = torch.cat((graph.base, graph.structural), dim=1).numpy()
                details = {"method": method, "trainable_parameters": 0, "encoder_uses_class_labels": False}
            else:
                embedding, details, state = fit_encoder(
                    method, graph, seed, config["dim"], config["epochs"], config["lr"],
                    config["max_edges"], config["device"], config["log_every"])
                torch.save(state, run_dir / f"{method}.pt")
            representation_seconds = time.perf_counter() - start
            probes, predictions = linear_probes(embedding, y, masks)
            np.savez_compressed(run_dir / f"{method}_embeddings.npz", embedding=embedding, **predictions)
            result = {
                "experiment_id": config["experiment_id"], "dataset": dataset, "seed": seed,
                "method": method, "dimension": embedding.shape[1],
                "representation_seconds": representation_seconds,
                "total_seconds": time.perf_counter() - start,
                "graph_sha256": dataset_meta["graph_sha256"],
                "original_attributes_used": False, "details": details, "probes": probes,
            }
            write_json(result_path, result)
            completed.append(result)
            print(f"[{dataset} seed={seed}] {method}: author_acc={probes['author']['test']['accuracy']:.4f} "
                  f"tuned_acc={probes['tuned']['test']['accuracy']:.4f} "
                  f"seconds={result['total_seconds']:.1f}", flush=True)
        return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["Cora", "CiteSeer", "Photo"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--landmarks", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--max-edges", type=int, default=50000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.jobs < 1 or args.max_edges < 1:
        parser.error("epochs, threads, jobs and max-edges must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu")
    output = (args.output or ROOT / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("All experiment outputs must stay inside downstream_task")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output directory is nonempty; use --resume or choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output)
    config["code_sha256"] = code_hash()
    identity = {k: v for k, v in config.items() if k not in ("resume", "jobs", "threads", "log_every", "output")}
    config["experiment_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest = output / "config.json"
    if manifest.exists() and json.loads(manifest.read_text())["experiment_id"] != config["experiment_id"]:
        parser.error("Existing experiment has different data/model/code settings")
    write_json(manifest, config)
    snapshot = output / "source"
    snapshot.mkdir(exist_ok=True)
    for source in sorted(ROOT.glob("*.py")):
        shutil.copy2(source, snapshot / source.name)
    provenance = ROOT / "reference" / "provenance.json"
    if provenance.exists():
        shutil.copy2(provenance, output / "reference_provenance.json")
    write_json(output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "device": args.device,
        "cuda_available": torch.cuda.is_available(), "cpu_threads_per_job": args.threads,
    })
    # Prepare serially so workers never race to download/process the same graph.
    for name in args.datasets:
        with threadpool_limits(limits=args.threads):
            load_graph(name, args.split_seed)
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker, initargs=(args.threads,)) as pool:
        pending = {pool.submit(run_one, config, name, seed): (name, seed)
                   for name in args.datasets for seed in args.seeds}
        for future in as_completed(pending):
            name, seed = pending[future]
            try:
                future.result()
            except Exception:
                failure = {"dataset": name, "seed": seed, "traceback": traceback.format_exc()}
                failures.append(failure)
                print(failure["traceback"], flush=True)
    write_json(output / "failures.json", failures)
    from report import generate_report
    generate_report(output)
    if failures:
        raise SystemExit(f"{len(failures)} jobs failed; inspect {output / 'failures.json'}")
    print(f"Completed. Report: {output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
