"""Encoders: ours ports, standard GNN baselines and the ICML 2023 reconstruction.

improvements/bc_optimization (the historical B/C/BC method definitions) are
imported via their full module paths; their VARIANTS tuples collide by name.
"""
from models.encoders import (METHODS, tiny_sage_weights, Ours, UniformScaledSAGEBlock,
                             OursUniform3, Baseline, make_model)
from models.icml2023 import reconstruct
