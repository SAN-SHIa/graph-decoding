"""Paired five-method experiment: construct each dataset/graph/split only once."""
import argparse
import csv
import gc
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from geoand.training import data as tdata
from geoand.training.loop import run_training
from geoand.runtime import env as env_mod
from geoand.runtime import logging as rtlog
from geoand.evaluation.metrics import dG
from geoand.runtime.env import seed_everything

PROTOCOL = 'structural5_lr002_v2'
METHODS = ('uniform', 'bc_skip', 'gat', 'proposed', 'gin')
FIELDS = ['dataset', 'seed', 'n', 'graph', 'architecture', 'epochs', 'lr', 'device',
          'train_nodes', 'test_nodes', 'dG_all', 'dG_train', 'dG_test',
          'num_parameters', 'train_seconds', 'num_scale_branches', 'num_dropout_sites',
          'landmarks', 'position_preprocessing_seconds', 'recovery_preprocessing_seconds',
          'targets_sha256', 'split_sha256', 'graph_sha256', 'protocol_version', 'structural_fields_sha256', 'input_features']


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(out/'run.log'), logging.StreamHandler()])
    rtlog.logger = logging.getLogger('semi_moon')
    device = env_mod.resolve_device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    seed_everything(args.seed)
    x, train, D, n = tdata.prepare_data(args.n, args.dataset, .7)
    cfg = dict(K=args.K, eball_percentile=5., eball_scaling_factor=2.7)
    protocol = dict(vars(args), actual_n=n, train_ratio=.7, graph=cfg,
                    protocol_version=PROTOCOL, learning_rates={method: .002 for method in METHODS},
                    gat_gin_input='fixed [int(undirected mean degree), n, zscore spectral score, zscore degree, zscore clustering]',
                    proposed_method='ICML2023 author method as ported from gnnrecover',
                    evaluation='final updated weights; dropout disabled; independent orthogonal alignment per subset',
                    targets_sha256=digest(x), split_sha256=digest(train.numpy()))
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    test = torch.ones(n, dtype=torch.bool)
    test[train] = False
    targets = torch.as_tensor(x, dtype=torch.float32)
    np.savez_compressed(out/'shared_data.npz', targets=x, train_indices=train.numpy())
    unsupported = []
    with (out/'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for graph, prepare in [('EBALL', tdata.prepare_eball_features), ('KNN', tdata.prepare_knn_features)]:
            A, edges, density = prepare(D, n, cfg)
            shared_fields = torch.cat((torch.tensor([int(tdata.calculate_average_degree(A)), n], dtype=torch.float32).repeat(n, 1), density), dim=1)
            np.savez_compressed(out/f'graph_{graph.lower()}.npz', edge_index=edges.numpy(), density=density.numpy(), input_fields=shared_fields.numpy())
            components = connected_components(A, directed=False, return_labels=False)
            for method in args.methods:
                if method == 'bc_skip' and components != 1:
                    unsupported.append(dict(dataset=args.dataset, seed=args.seed, graph=graph,
                                            architecture=method, reason=f'bc_skip requires connected graph; found {components} components'))
                    (out/'unsupported.json').write_text(json.dumps(unsupported, indent=2)+'\n')
                    rtlog.logger.warning('%s/%s unsupported: %s connected components', graph, method, components)
                    continue
                seed_everything(args.seed)
                stats = {}
                lr = protocol['learning_rates'][method]
                path = out/method/f'training_{graph.lower()}.csv'
                path.parent.mkdir(exist_ok=True)
                aligned, score, _ = run_training(
                    n, x, train, edges, density, A, graph,
                    {'epochs': args.epochs, 'lr': lr}, cfg, args.seed, device,
                    input_features='global_local', architecture=method, num_layers=3,
                    dropout_p=.3, dropout_extra_layers=True, scale_extra_layers=True,
                    landmarks=args.landmarks, history_path=path, run_stats=stats, return_all_scales=True)
                prediction = torch.as_tensor(aligned, dtype=torch.float32)
                row = dict(dataset=args.dataset, seed=args.seed, n=n, graph=graph,
                           architecture=method, epochs=args.epochs, lr=lr, device=str(device),
                           protocol_version=PROTOCOL, structural_fields_sha256=digest(shared_fields.numpy()),
                           input_features='scalar_n' if method == 'proposed' else 'global_local+landmark' if method == 'bc_skip' else 'global_local',
                           train_nodes=len(train), test_nodes=int(test.sum()), dG_all=score,
                           dG_train=float(dG(targets[train], prediction[train])),
                           dG_test=float(dG(targets[test], prediction[test])), **stats,
                           targets_sha256=protocol['targets_sha256'], split_sha256=protocol['split_sha256'],
                           graph_sha256=digest(edges.numpy()))
                if not all(np.isfinite(row[key]) for key in ('dG_all', 'dG_train', 'dG_test')):
                    raise FloatingPointError(f'Invalid metrics: {row}')
                writer.writerow(row)
                handle.flush()
                np.savez_compressed(out/method/f'aligned_{graph.lower()}.npz', aligned=aligned)
                rtlog.logger.info('%s/%s: dG_all=%.6f dG_test=%.6f', graph, method, score, row['dG_test'])
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
    (out/'status.txt').write_text('complete\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='moon')
    parser.add_argument('--K', type=int, default=900)
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--landmarks', type=int, default=500)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.n < 3 or not 1 <= args.K < args.n or args.landmarks < 2:
        parser.error('Need epochs>=1, n>=3, 1<=K<n, landmarks>=2')
    run(args)
