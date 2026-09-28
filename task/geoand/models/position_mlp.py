import torch.nn as nn

class PositionMLP(nn.Module):
    """Landmark-hop features -> 32 -> 32 -> coordinates; no message passing.

    This ports the downstream position-only architecture, not its BCE objective
    or checkpoint. Geometry training uses a fresh, nonzero-initialized 2D head.
    data.x must contain precomputed, standardized log1p landmark distances.
    """
    num_scale_branches = 0
    num_dropout_sites = 0

    def __init__(self, landmarks=500, output_dim=2):
        super().__init__()
        for name, value in (("landmarks", landmarks), ("output_dim", output_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.landmarks = landmarks
        self.position_projection = nn.Sequential(nn.Linear(landmarks, 32), nn.LeakyReLU())
        self.position_skip = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, output_dim))

    def forward(self, data, return_scales=False):
        if data.x.ndim != 2 or data.x.shape[1] != self.landmarks:
            raise ValueError(f"Expected {self.landmarks} landmark feature columns")
        z = self.position_skip(self.position_projection(data.x))
        return (z, ()) if return_scales else z
