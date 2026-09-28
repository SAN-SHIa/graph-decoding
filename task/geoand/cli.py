import os
import csv
import argparse
import yaml
import torch
from geoand.models import GraphSAGE_SimpleScale, GraphSAGE_UniformScale
from geoand.evaluation.metrics import dG
from geoand.runtime import logging as rtlog
from geoand.runtime.logging import setup_logger, make_run_dir
from geoand.runtime.env import resolve_device, seed_everything
from geoand.training import data as tdata
from geoand.training.loop import run_training
from geoand.visualization.plots import visualize_scale_distribution, visualize_uniform_scales
from geoand.runtime.process import spawn_detached_viz

def load_config(config_path):
    """Load configuration from YAML; missing keys fall back to inline defaults."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Config file must be a YAML mapping")
    return loaded

def main():
    """Main execution flow."""
    parser = argparse.ArgumentParser(description="Graph Decoding on 2D datasets")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name: moon, circles, spiral, swissroll2d, scurve2d, clusters, grid, ring, line, wave")
    parser.add_argument("--n", type=int, default=None, help="Number of samples")
    parser.add_argument("--K", type=int, default=None, help="Parameter K for KNN graph")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--input-features", choices=list(GraphSAGE_SimpleScale.INPUT_DIMS), default=None,
                        help="First-layer input: global (2), local (3), or global_local (5)")
    parser.add_argument("--compare-input-features", action="store_true",
                        help="Train all three input variants on the same graphs and training split")
    parser.add_argument("--landmarks", type=int, default=None, help="Number of graph-hop landmarks for position_mlp/bc_skip (default 500)")
    parser.add_argument("--architecture", choices=["legacy", "uniform", "position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"], default=None,
                        help="uniform: L complete graph/scale/dropout blocks and a shared MLP head; pgnn: official ICML 2019 P-GNN backbone; "
                             "bc_skip_main/bc_skip_bypass: BCSkip ablations keeping only the GraphSAGE trunk / the position-skip path; legacy: previous architecture")
    parser.add_argument("--pgnn-input", choices=["structural", "ones"], default=None,
                        help="pgnn first-layer input: structural (5 structural fields, like the SAGE baselines) or "
                             "ones (official feature-free treatment: single all-ones column, as in the official "
                             "email dataset / --rm_feature mode)")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of neighbor-aggregating GraphSAGE layers (default: 3)")
    parser.add_argument("--compare-depths", type=int, nargs="+", default=None,
                        help="Compare specified depths on the same graph/split; include 3 as the baseline, e.g. 1 2 3 4 5")
    parser.add_argument("--scale-extra-layers", action=argparse.BooleanOptionalAction, default=None,
                        help="Density-scale each extra 128-channel layer (default: true); --no-scale-extra-layers restores the previous depth experiment")
    parser.add_argument("--dropout-p", type=float, default=None, help="Dropout probability for 128-channel blocks, in [0,1); 0 disables dropout")
    parser.add_argument("--dropout-extra-layers", action=argparse.BooleanOptionalAction, default=None,
                        help="Apply dropout after each extra 128-channel block; placement defaults to the selected config")
    parser.add_argument("--no-viz", action="store_true", help="Skip scale plots and background visualization")
    parser.add_argument("--experiment-dir", type=str, default=None,
                        help="Parent directory shared by dataset runs (default: batch environment or a new tmux-session/time directory)")
    parser.add_argument("--device", type=str, default=None,
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Device to run training on (default: auto = CUDA > MPS > CPU)")
    parser.add_argument("--viz-concurrency", type=int, default=None,
                        help="Max concurrent background viz workers (flock per GPU; 0 disables the limit)")
    # get config
    args = parser.parse_args()
    config = load_config(args.config)
    task_cfg = config.get("task", {})
    graph_cfg = config.get("graph", {})
    if args.K is not None:
        graph_cfg["K"] = args.K
    training_cfg = config.get("training", {})
    if args.epochs is not None:
        training_cfg["epochs"] = args.epochs
    architecture = args.architecture or config.get("model", {}).get("architecture", "legacy")
    if architecture not in ("legacy", "uniform", "position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
        parser.error(f"Unknown model.architecture: {architecture!r}")
    input_features = args.input_features or config.get("model", {}).get("input_features", "global")
    if input_features not in GraphSAGE_SimpleScale.INPUT_DIMS and not (architecture in ("position_mlp", "bc_skip_bypass") and input_features == "landmark"):
        parser.error(f"Unknown model.input_features: {input_features!r}")
    pgnn_input = args.pgnn_input or config.get("model", {}).get("pgnn_input", "structural")
    if pgnn_input not in ("structural", "ones"):
        parser.error(f"Unknown model.pgnn_input: {pgnn_input!r}")
    if pgnn_input != "structural" and architecture != "pgnn":
        parser.error("--pgnn-input only applies to the pgnn architecture")
    feature_modes = list(GraphSAGE_SimpleScale.INPUT_DIMS) if args.compare_input_features else [input_features]
    num_layers = args.num_layers if args.num_layers is not None else int(config.get("model", {}).get("num_layers", 3))
    scale_extra_layers = (args.scale_extra_layers if args.scale_extra_layers is not None
                          else config.get("model", {}).get("scale_extra_layers", True))
    if not isinstance(scale_extra_layers, bool):
        parser.error("model.scale_extra_layers must be a YAML boolean")
    dropout_p = args.dropout_p if args.dropout_p is not None else config.get("model", {}).get("dropout_p", 0.3)
    dropout_extra_layers = (args.dropout_extra_layers if args.dropout_extra_layers is not None
                            else config.get("model", {}).get("dropout_extra_layers", False))
    if isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float)) or not 0 <= dropout_p < 1:
        parser.error("model.dropout_p must be a finite number in [0, 1)")
    if not isinstance(dropout_extra_layers, bool):
        parser.error("model.dropout_extra_layers must be a YAML boolean")
    if architecture == "uniform" and (not scale_extra_layers or not dropout_extra_layers):
        parser.error("uniform architecture requires scale_extra_layers=true and dropout_extra_layers=true")
    depths = args.compare_depths if args.compare_depths is not None else [num_layers]
    if architecture != "position_mlp" and (num_layers < 1 or any(depth < 1 for depth in depths) or len(depths) != len(set(depths))):
        parser.error("Depths must be distinct positive integers")
    if args.compare_depths is not None:
        if args.compare_input_features:
            parser.error("Compare depth or input features in a single run, not both")
        if args.num_layers is not None:
            parser.error("Use either --num-layers or --compare-depths")
        if 3 not in depths:
            parser.error("--compare-depths must include depth 3 as the within-architecture baseline")
    landmarks = args.landmarks if args.landmarks is not None else config.get("model", {}).get("landmarks", 500)
    if isinstance(landmarks, bool) or not isinstance(landmarks, int) or landmarks < 1:
        parser.error("model.landmarks must be a positive integer")
    if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
        overrides_used = (args.compare_depths is not None or args.compare_input_features or args.num_layers is not None
                          or args.input_features is not None or args.dropout_p is not None
                          or args.scale_extra_layers is not None or args.dropout_extra_layers is not None
                          or (args.landmarks is not None and architecture == "pgnn"))
        if overrides_used:
            parser.error(f"{architecture} has a fixed architecture; depth/input/gate/dropout"
                         + ("/landmark" if architecture == "pgnn" else "") + " overrides are unsupported")
        input_features = ("landmark" if architecture in ("position_mlp", "bc_skip_bypass")
                          else ("ones" if pgnn_input == "ones" else "global_local"))
        if architecture in ("gat", "gin", "proposed"):
            input_features = "scalar_n" if architecture == "proposed" else "global_local"
        feature_modes = [input_features]
        num_layers = {"position_mlp": 0, "bc_skip": 3, "bc_skip_main": 3, "bc_skip_bypass": 0, "pgnn": 2, "gat": 3, "gin": 3, "proposed": 0}[architecture]
        depths = [num_layers]
        scale_extra_layers = dropout_extra_layers = False
        dropout_p = {"position_mlp": 0.0, "bc_skip": .3, "bc_skip_main": .3, "bc_skip_bypass": 0.0, "pgnn": .5, "gat": .5, "gin": .5, "proposed": 0.0}[architecture]
    runtime_cfg = config.get("runtime", {})
    viz_cfg = config.get("visualization", {})
    n = args.n if args.n is not None else int(task_cfg.get("n", 5000))
    dataset_name = args.dataset if args.dataset is not None else task_cfg.get("dataset", "moon")
    train_ratio = float(task_cfg.get("train_ratio", 0.7))
    # log & seed & device
    seed = args.seed if args.seed is not None else int(runtime_cfg.get("seed", 0))
    run_dir = make_run_dir(dataset_name=dataset_name, experiment_dir=args.experiment_dir, seed=seed)
    rtlog.logger = setup_logger("semi_moon", dataset_name=dataset_name, log_dir=run_dir)
    rtlog.logger.info(f"📂 Output directory: {run_dir}")

    seed_everything(seed)

    device_str = args.device if args.device is not None else runtime_cfg.get("device", "auto")
    device = resolve_device(device_str)

    rtlog.logger.info(f"🚀 Running on dataset: {dataset_name}")
    rtlog.logger.info(f"📌 Config: n={n}, train_ratio={train_ratio}, seed={seed}")
    rtlog.logger.info(f"🖥️ Device: {device}")
    if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed") and not args.no_viz:
        rtlog.logger.info("This architecture skips legacy GraphSAGE-labelled plots. "
                    "Reconstructions and weights will be saved beside each training CSV.")
    
    # prepare data & construct network
    x, train_ind, D, n = tdata.prepare_data(n, dataset_name, train_ratio)
    A_eball, edge_index_eball, density_eball = tdata.prepare_eball_features(D, n, graph_cfg)
    A_knn, edge_index_knn, density_knn = tdata.prepare_knn_features(D, n, graph_cfg)
    
    n_concurrency = int(viz_cfg.get("n_concurrency", 15))
    if args.viz_concurrency is not None:
        n_concurrency = args.viz_concurrency
    log_file = os.path.join(run_dir, f"{dataset_name}.log")

    # Record the effective CLI/config choices alongside the comparison metrics.
    effective_config = {
        "task": {**task_cfg, "dataset": dataset_name, "n": n, "train_ratio": train_ratio},
        "graph": graph_cfg,
        "training": {"epochs": 100, "lr": 0.002, **training_cfg},
        "model": {"architecture": architecture, "input_features": input_features, "compared_input_features": feature_modes,
                  "num_layers": num_layers, "compared_depths": depths, "scale_extra_layers": scale_extra_layers,
                  "dropout_p": dropout_p, "dropout_extra_layers": dropout_extra_layers,
                  **({"landmarks": landmarks, "loss": "dG", "output_dim": 2,
                      "disconnected_policy": "error"} if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass") else
                     {"anchor_sampling": "official get_random_anchorset(c=1), once per graph and seed",
                      "anchor_distance": "unweighted undirected shortest paths, weight 1/(1+hops)",
                      "official_pgnn_commit": "74a7d3ed4af435d74dccc7bb8751d3f1789c5bce",
                      "pgnn_input": pgnn_input,
                      "loss": "dG", "output_dim": 2, "disconnected_policy": "error"} if architecture == "pgnn" else
                     {"landmarks": landmarks, "loss": "dG", "output_dim": 2,
                      "evaluation": "final updated weights, dropout disabled, last sampled input"}
                     if architecture in ("gat", "gin", "proposed") else {})},
        "runtime": {**runtime_cfg, "seed": seed, "device": str(device)},
        "visualization": {**viz_cfg, "n_concurrency": n_concurrency, "enabled": not args.no_viz},
    }
    with open(os.path.join(run_dir, "run_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(effective_config, f, sort_keys=False)

    test_mask = torch.ones(n, dtype=torch.bool)
    test_mask[train_ind] = False
    x_cpu = torch.as_tensor(x, dtype=torch.float32)
    metrics_path = os.path.join(run_dir, "metrics.csv")
    fields = ["dataset", "seed", "n", "graph", "architecture", "input_features", "in_channels", "num_layers", "scale_extra_layers", "num_scale_branches", "dropout_p", "dropout_extra_layers", "num_dropout_sites", "num_parameters", "train_seconds",
              "epochs", "lr", "train_nodes", "test_nodes", "dG_all", "dG_train", "dG_test",
              "landmarks", "position_preprocessing_seconds", "anchor_sets", "anchor_preprocessing_seconds", "recovery_preprocessing_seconds"]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, depth in [(mode, depth) for mode in feature_modes for depth in depths]:
            # All variants reuse these exact graph tensors, densities and indices.
            if args.compare_depths is not None:
                mode_dir = os.path.join(run_dir, f"depth_{depth}")
            else:
                mode_dir = os.path.join(run_dir, mode) if args.compare_input_features else run_dir
            os.makedirs(mode_dir, exist_ok=True)
            viz_results = {}
            for tag, A, edge_index, density in [
                ("EBALL", A_eball, edge_index_eball, density_eball),
                ("KNN", A_knn, edge_index_knn, density_knn),
            ]:
                run_stats = {}
                aligned, score, scales = run_training(
                    n, x, train_ind, edge_index, density, A, tag,
                    training_cfg, graph_cfg, seed, device, input_features=mode,
                    history_path=os.path.join(mode_dir, f"training_{tag.lower()}.csv"),
                    num_layers=depth, run_stats=run_stats, scale_extra_layers=scale_extra_layers,
                    dropout_p=dropout_p, dropout_extra_layers=dropout_extra_layers,
                    architecture=architecture, return_all_scales=True, landmarks=landmarks,
                    pgnn_input=pgnn_input)
                rec_cpu = torch.as_tensor(aligned, dtype=torch.float32)
                train_score = float(dG(x_cpu[train_ind], rec_cpu[train_ind])) if len(train_ind) else float("nan")
                test_score = float(dG(x_cpu[test_mask], rec_cpu[test_mask])) if test_mask.any() else float("nan")
                writer.writerow({
                    "dataset": dataset_name, "seed": seed, "n": n, "graph": tag,
                    "architecture": architecture, "input_features": mode,
                    "in_channels": (1 if architecture == "proposed" else
                                    5 if architecture in ("gat", "gin") else
                                    min(n, landmarks) if architecture in ("position_mlp", "bc_skip_bypass") else
                                    37 if architecture in ("bc_skip", "bc_skip_main") else
                                    1 if architecture == "pgnn" and pgnn_input == "ones" else
                                    5 if architecture == "pgnn" else GraphSAGE_SimpleScale.INPUT_DIMS[mode]),
                    "num_layers": depth, "scale_extra_layers": scale_extra_layers,
                    "dropout_p": dropout_p, "dropout_extra_layers": dropout_extra_layers, **run_stats,
                    "epochs": int(training_cfg.get("epochs", 100)), "lr": float(training_cfg.get("lr", 0.002)),
                    "train_nodes": len(train_ind), "test_nodes": int(test_mask.sum()),
                    "dG_all": score, "dG_train": train_score, "dG_test": test_score,
                })
                f.flush()
                rtlog.logger.info(f"{tag}/{mode}/depth{depth}: dG_all={score:.6f}, dG_train={train_score:.6f}, dG_test={test_score:.6f}")
                viz_results[f"GraphSAGE_SimpleScale_{tag}"] = (aligned, score)
                if not args.no_viz and architecture not in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
                    scale_dir = os.path.join(mode_dir, "scale_analysis", tag.lower())
                    if architecture == "uniform":
                        visualize_uniform_scales(scales, scale_dir, logger)
                    else:
                        visualize_scale_distribution(scales[0], scales[1], scale_dir, logger)

            if not args.no_viz and architecture not in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
                # Comparison workers get separate logs while training continues.
                viz_log_file = os.path.join(mode_dir, "visualization.log") if args.compare_input_features or args.compare_depths is not None else log_file
                spawn_detached_viz(viz_log_file, x, A_eball, viz_results, n, dataset_name, viz_cfg, mode_dir,
                                   n_concurrency=n_concurrency, logger=rtlog.logger)
                rtlog.logger.info(f"🎨 visualization started in background, output: {mode_dir} (progress: tail -f {viz_log_file})")
    rtlog.logger.info(f"Comparison metrics saved to: {metrics_path}")

if __name__ == "__main__":
    main()
