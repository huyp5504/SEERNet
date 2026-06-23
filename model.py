"""SEERNet: a physics-constrained neural-network surrogate for single-event-effect
(SEE) rate prediction.

The network has three parts (cf. the paper, "Network Architecture Design"):

  1. Environmental Feature Extraction Network -- a multi-scale 1-D CNN that
     compresses the incident particle energy spectra into a feature vector.
  2. Physical Parameter Encoder Network -- an MLP that encodes the shielding
     thickness and device cross-section (Weibull) parameters.
  3. Feature fusion + multi-head output -- the two feature vectors are
     concatenated, passed through a shared trunk, and decoded by task-specific
     heads into the shielded spectra, the LET spectrum, the proton and
     heavy-ion cross sections, and the four SEE rates.
"""
from __future__ import annotations

import torch
from torch import nn

from config import Config


class MultiScaleConvBlock(nn.Module):
    """Residual block with three parallel convolutions (kernels 3 / 7 / 15) so
    that both fine spectral structure and long-range cross-energy correlations
    are captured."""

    def __init__(self, channels: int):
        super().__init__()
        branch = channels // 3
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, branch, kernel_size=3, padding=1),
            nn.Conv1d(channels, branch, kernel_size=7, padding=3),
            nn.Conv1d(channels, channels - 2 * branch, kernel_size=15, padding=7),
        ])
        self.proj = nn.Sequential(
            nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=1), nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.relu(self.proj(x) + residual)


class EnvironmentalFeatureExtractor(nn.Module):
    """Multi-scale 1-D CNN over the (channels x energy) spectra tensor."""

    def __init__(self, config: Config):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(config.spectrum_channels, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(),
            MultiScaleConvBlock(128),
            MultiScaleConvBlock(128),
            nn.Conv1d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm1d(192), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(192, config.feature_dim), nn.ReLU(),
        )

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        return self.network(spectra)


class PhysicalParameterEncoder(nn.Module):
    """MLP over the scalar shielding / device parameters (four hidden layers,
    each followed by ReLU and BatchNorm)."""

    def __init__(self, config: Config):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = config.param_dim
        for hidden in (128, 128, 192, config.feature_dim):
            layers += [nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU()]
            in_dim = hidden
        self.network = nn.Sequential(*layers)

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        return self.network(params)


class SEERNet(nn.Module):
    """The full surrogate network.

    The five output heads predict, in log10 units, the shielded spectra, the
    LET spectrum, the proton and heavy-ion cross sections, and the four SEE
    rates (cosmic-ray proton, trapped proton, heavy ion, total)."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.environment = EnvironmentalFeatureExtractor(config)
        self.physics = PhysicalParameterEncoder(config)
        self.fusion = nn.Sequential(
            nn.Linear(config.feature_dim * 2, config.fusion_dim),
            nn.BatchNorm1d(config.fusion_dim), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(config.fusion_dim, config.fusion_dim), nn.ReLU(),
        )
        self.shield_head = self._head(config.spectrum_channels * config.spectrum_length)
        self.let_head = self._head(config.spectrum_length)
        self.sigma_proton_head = self._head(config.proton_sigma_points)
        self.sigma_heavy_head = self._head(config.heavy_sigma_points)
        self.rate_head = self._head(4)

    def _head(self, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(self.config.fusion_dim, 256), nn.ReLU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, spectra: torch.Tensor, params: torch.Tensor) -> dict[str, torch.Tensor]:
        features = torch.cat([self.environment(spectra), self.physics(params)], dim=1)
        shared = self.fusion(features)
        b = spectra.shape[0]
        return {
            "shield_spectra": self.shield_head(shared).view(
                b, self.config.spectrum_channels, self.config.spectrum_length),
            "let_spectrum": self.let_head(shared),
            "sigma_proton": self.sigma_proton_head(shared),
            "sigma_heavy_ion": self.sigma_heavy_head(shared),
            "rates": self.rate_head(shared),
        }
