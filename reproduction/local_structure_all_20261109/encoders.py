"""Experimental 13-channel models; keep the historical shared weights and RNG."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'task'))
sys.path.insert(0, str(PROJECT / 'task/downstream_task'))
from geoand.models.bc_skip import BCSkip
from models.bc_optimization import SkipLandmarkEncoder


def expand_structure(model):
    # Original input: global(2), EDC(3), position(32).
    # Expanded input: global(2), EDC(3), extras(10), position(32).
    # fork_rng keeps subsequent dropout exactly on the historical RNG stream.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        old = model.layers[0]
        new = SAGEConv(47, 128)
        for name in ('lin_l', 'lin_r'):
            source, target = getattr(old, name), getattr(new, name)
            target.weight.normal_(0, 1e-3)
            target.weight[:, :5].copy_(source.weight[:, :5])
            target.weight[:, 15:].copy_(source.weight[:, 5:])
            if source.bias is not None:
                target.bias.copy_(source.bias)
        model.layers[0] = new
        for i, old_gate in enumerate(model.gates):
            gate = nn.Linear(13, 128)
            gate.weight[:, 3:].uniform_(-1 / math.sqrt(13), 1 / math.sqrt(13))
            gate.weight[:, :3].copy_(old_gate.weight)
            gate.bias.copy_(old_gate.bias)
            model.gates[i] = gate


class Geometry13(BCSkip):
    def __init__(self, landmarks=500, output_dim=2):
        super().__init__(landmarks, output_dim)
        expand_structure(self)

    def forward(self, data, return_scales=False):
        if data.x.shape[1] != 15 or data.positions.shape[1] != self.landmarks:
            raise ValueError('Expected global(2) + structural(13), and fixed landmark positions')
        structural = data.x[:, 2:]
        fields = torch.cat((torch.log1p(data.x[:, :2]), structural), 1)
        x = torch.cat((fields, self.position_projection(data.positions)), 1)
        scales = []
        for i, layer in enumerate(self.layers):
            x = layer(x, data.edge_index)
            if i < 2:
                scale = self.gates[i](structural)
                scales.append(scale)
                x = x * (1 + scale)
            x = F.leaky_relu(x)
            if i < 2:
                x = F.dropout(x, p=.3, training=self.training)
        z = self.output_mlp(x) + self.position_skip(self.position_projection(data.positions))
        return (z, tuple(scales)) if return_scales else z


class Downstream13(SkipLandmarkEncoder):
    def __init__(self, landmarks=500, dim=8):
        super().__init__(landmarks, dim)
        expand_structure(self)


def shared_state(state):
    """Extract original-shaped weights for initialization identity checks."""
    result = {}
    for key, value in state.items():
        if key in ('layers.0.lin_l.weight', 'layers.0.lin_r.weight') and value.shape[1] == 47:
            value = torch.cat((value[:, :5], value[:, 15:]), 1)
        elif key in ('gates.0.weight', 'gates.1.weight') and value.shape[1] == 13:
            value = value[:, :3]
        result[key] = value
    return result
