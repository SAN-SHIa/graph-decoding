"""Rotation/reflection-invariant mean reconstruction MSE."""

import torch

def dG(A, B):
    S = A.T @ B
    U, Sigma, V = torch.svd(S)
    R = U @ V.T
    AR = A @ R
    return ((AR - B) ** 2).sum(1).mean()
