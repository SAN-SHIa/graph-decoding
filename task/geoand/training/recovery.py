import csv
import json
import logging
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import orthogonal_procrustes
import torch
import torch.nn as nn
from torch_geometric.data import Data
from tqdm import trange
from geoand.evaluation.metrics import dG
from geoand.runtime.env import seed_everything
from geoand.training.features import stationary
from geoand.models.baselines import Net, GAT, GIN

def proposed_distances(A):
    """Cache fixed, directed weighted graph distances once, on CPU.

    For KNN, outdegree is the original K. For E-ball we use each node's
    outdegree, as in gnnrecover.reconstruct_full. No target coordinates enter.
    Uniform rescaling of A (1/n versus 1/K) leaves its eigenvector unchanged.
    """
    n = A.shape[0]
    pr = np.maximum(stationary(A), 1e-9)
    degree = np.diff(A.indptr)
    scale = (degree / (pr * n * n)) ** .25
    fr, to = A.nonzero()
    weights = csr_matrix((scale[fr], (fr, to)), shape=A.shape)
    return shortest_path(weights, directed=True, method="D")

def proposed_embedding(distances, selected):
    """Original landmark reconstruction, with float64 matrix algebra on device."""
    n = distances.shape[0]
    selected = torch.as_tensor(selected, dtype=torch.long, device=distances.device)
    m = selected.numel()
    spd = distances[selected].clone()
    missing = torch.isinf(spd)
    spd[missing] = 0
    spd[missing] = spd.max()  # original finite-max disconnected fill, per sample
    sspd = spd[:, selected]
    squared = ((sspd + sspd.T) / 2).square()
    H = torch.eye(m, dtype=distances.dtype, device=distances.device) - 1 / n
    kernel = -H @ squared @ H / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(kernel)
    landmarks = eigenvectors[:, -2:] * eigenvalues[-2:]
    rec = landmarks[spd.argmin(dim=0)]
    rec[selected] = landmarks
    return rec.float()

def run_recovery_training(n, x, train_ind, edge_index, A, tag, training_cfg, seed,
                          device, architecture, landmarks=500, history_path=None,
                          run_stats=None, return_all_scales=False, input_fields=None):
    if architecture not in ("gat", "gin", "proposed"):
        raise ValueError(f"Unknown recovery method: {architecture}")
    epochs = int(training_cfg.get("epochs", 100))
    m = min(n, int(landmarks))
    if epochs < 1 or m < 2 or not 0 < len(train_ind) <= n:
        raise ValueError("Need positive epochs, >=2 landmarks and nonempty training nodes")
    device = torch.device(device)
    seed_everything(seed)
    if architecture != "proposed" and (input_fields is None or input_fields.shape != (n, 5)):
        raise ValueError("GAT/GIN require the shared N x 5 global+structural fields")
    net = {"gat": lambda: GAT(input_dim=5), "gin": lambda: GIN(input_dim=5), "proposed": Net}[architecture]().to(device)
    lr = float(training_cfg.get("lr", .002))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    targets = torch.as_tensor(x, dtype=torch.float32, device=device)
    indices = train_ind.to(device)
    preprocessing_start = time.perf_counter()
    distances = None
    if architecture == "proposed":
        logging.getLogger("semi_moon").info("Proposed: caching directed weighted shortest paths on CPU")
        distances = torch.as_tensor(proposed_distances(A), dtype=torch.float64, device=device)
        scalar_input = torch.tensor([(n - 3000) / 3000], device=device)
        rng = np.random.RandomState(seed)
    else:
        data = Data(x=input_fields.to(device), edge_index=edge_index.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    preprocessing_seconds = time.perf_counter() - preprocessing_start
    start = time.perf_counter()
    history = []
    net.train()
    for epoch in trange(epochs, desc=f"{architecture}_{tag}"):
        if architecture == "proposed":
            selected = rng.choice(n, m, replace=False)
            rec_orig = proposed_embedding(distances, selected)
            rec = rec_orig * net(scalar_input).sqrt()
        else:
            rec = net(data)
        loss = dG(targets[indices], rec[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{architecture}: nonfinite loss at epoch {epoch+1}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append((epoch + 1, float(loss.detach())))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    net.eval()
    # Use the last sampled identifiers/landmarks, updated weights, no dropout.
    with torch.no_grad():
        rec = rec_orig * net(scalar_input).sqrt() if architecture == "proposed" else net(data)
    rec_np = rec.cpu().numpy()
    R, _ = orthogonal_procrustes(x, rec_np)
    aligned = rec_np @ R.T
    score = float(dG(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(aligned, dtype=torch.float32)))
    if not np.isfinite(score):
        raise FloatingPointError(f"{architecture}: nonfinite evaluation")
    if run_stats is not None:
        run_stats.update(num_parameters=sum(p.numel() for p in net.parameters()),
                         train_seconds=elapsed, num_scale_branches=0,
                         num_dropout_sites=0 if architecture == "proposed" else 2,
                         landmarks=m if architecture == "proposed" else 0, recovery_preprocessing_seconds=preprocessing_seconds)
    if history_path is not None:
        path = Path(history_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_dG"])
            writer.writerows(history)
        metadata = dict(architecture=architecture, device=str(device), epochs=epochs, lr=lr,
                        landmarks=m if architecture == "proposed" else 0, seed=seed, loss="dG", output_dim=2,
                        input_features="scalar_n" if architecture == "proposed" else "global_local",
                        in_channels=1 if architecture == "proposed" else 5,
                        evaluation="final updated parameters, dropout off, last sampled input",
                        resampling="landmarks per iteration" if architecture == "proposed" else "none: fixed shared structural fields",
                        graph_degree="outdegree per node" if architecture == "proposed" else "integer-truncated undirected mean degree (same as uniform)",
                        disconnected_policy="per-sample finite maximum" if architecture == "proposed" else "unchanged graph",
                        distance_backend="scipy CPU cached all-pairs" if distances is not None else None,
                        matrix_backend=str(device), preprocessing_seconds=preprocessing_seconds)
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
        torch.save(dict(model_state_dict=net.state_dict(), **metadata), path.with_suffix(".pt"))
        inputs = {"rec_orig": rec_orig.cpu().numpy(), "selected": selected} if architecture == "proposed" else {"input_fields": data.x.cpu().numpy()}
        np.savez_compressed(path.with_suffix(".npz"), targets=x, reconstruction=rec_np,
                            aligned=aligned, train_indices=train_ind.cpu().numpy(),
                            edge_index=edge_index.cpu().numpy(), **inputs)
    if return_all_scales:
        return aligned, score, ()
    return aligned, score, None, None
