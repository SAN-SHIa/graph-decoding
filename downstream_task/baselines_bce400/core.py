"""Adapter to the unchanged historical edge-BCE baseline trainer."""
from training import fit_encoder

VARIANTS = ("gcn", "gat", "gin", "sage", "pna", "ours", "ours_uniform3")


def fit(variant, graph, positions, seed, checkpoints, device, emit, log_every=50):
    if variant not in VARIANTS or len(checkpoints) != 1:
        raise ValueError("One fixed final checkpoint required")
    epoch = checkpoints[0]
    z, details, state = fit_encoder(variant, graph, seed, 8, epoch, .004, 50000, device, log_every)
    details.update(variant=variant, dimension=8, positive_walk_pairs_per_epoch=0,
                   positive_pair_budget=details["positive_edges_per_epoch"],
                   pretraining="edge_reconstruction", weight_decay=0, clipnorm=1.,
                   landmark_features_used=False)
    for row in details["history"]:
        row["edge_bce"] = row["loss"]
    emit(epoch, z, details, state)
