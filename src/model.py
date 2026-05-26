"""Coordinate MLP with NeRF-style positional encoding."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np


class PositionalEncoding(nn.Module):
    """gamma(p) = [p, sin(2^0 pi p), cos(2^0 pi p), ..., sin(2^(L-1) pi p), cos(2^(L-1) pi p)]"""

    def __init__(self, num_freqs: int = 10, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        freqs = 2.0 ** torch.linspace(0, num_freqs - 1, num_freqs) * np.pi
        self.register_buffer("freq_bands", freqs)  # (L,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 2)
        out = [x] if self.include_input else []
        for f in self.freq_bands:
            out.append(torch.sin(f * x))
            out.append(torch.cos(f * x))
        return torch.cat(out, dim=-1)

    @property
    def out_dim(self) -> int:
        base = 2 if self.include_input else 0
        return base + 2 * 2 * self.num_freqs  # sin/cos for each of (x, y) at L frequencies


class CoordMLP(nn.Module):
    """MLP that maps a 2D coordinate to an RGB colour: (x, y) -> (R, G, B)."""

    def __init__(self, num_freqs: int = 10, hidden_dim: int = 128, num_layers: int = 4):
        super().__init__()
        self.pe = PositionalEncoding(num_freqs=num_freqs, include_input=True)
        in_dim = self.pe.out_dim

        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        layers += [nn.Linear(hidden_dim, 3), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(self.pe(coords))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SineLayer(nn.Module):
    """A single linear layer followed by sin activation, with the SIREN-specific init."""

    def __init__(self, in_features: int, out_features: int, is_first: bool = False, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)

        with torch.no_grad():
            if is_first:
                # uniform in [-1/in, 1/in]
                self.linear.weight.uniform_(-1.0 / in_features, 1.0 / in_features)
            else:
                # uniform in [-sqrt(6/in)/omega_0, sqrt(6/in)/omega_0]
                bound = (6.0 / in_features) ** 0.5 / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN: coord MLP with sine activations. No positional encoding needed."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 4, omega_0: float = 30.0):
        super().__init__()
        layers = [SineLayer(2, hidden_dim, is_first=True, omega_0=omega_0)]
        for _ in range(num_layers - 2):
            layers.append(SineLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0))
        # final layer: linear + sigmoid (no sin) so we get smooth RGB output in [0, 1]
        layers.append(nn.Linear(hidden_dim, 3))
        layers.append(nn.Sigmoid())
        # init the final linear layer with the same SIREN scheme
        with torch.no_grad():
            bound = (6.0 / hidden_dim) ** 0.5 / omega_0
            layers[-2].weight.uniform_(-bound, bound)
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)