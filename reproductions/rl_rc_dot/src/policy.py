"""Custom feature extractor for RL-RC-DoT (paper appendix 7.1.2, Figure 7).

per-MB statistics -> 3 compact conv layers (3x3/4x4, stride 1) + ReLU ->
flatten -> spatial FC + LayerNorm + ReLU -> concat global stats ->
FC64 + LayerNorm + Tanh -> 64-dim shared latent feeding the actor, critic,
and macro-block reward prediction heads.
"""
import math
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _ortho_init(module, gain=1.0):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class StatsCNNExtractor(BaseFeaturesExtractor):
    """Compact CNN over per-MB maps + concat global stats -> 64-dim latent."""

    def __init__(self, observation_space, latent_dim=64):
        super().__init__(observation_space, features_dim=latent_dim)
        c, mb_h, mb_w = observation_space.spaces["mb"].shape
        g_dim = observation_space.spaces["global"].shape[0]
        # Paper Appendix 7.1.2: compact 3-layer CNN with 3x3/4x4 kernels, stride 1.
        # Channel widths 16/32/16 keep spatial_fc compact (8816 -> 128) while
        # preserving full MB spatial resolution.
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=4, stride=1, padding=1), nn.ReLU(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, mb_h, mb_w)).flatten(1).shape[1]
        # Figure 7: spatial FC/ReLU before fusion, shared FC64/Tanh after fusion.
        # LayerNorm prevents fan-in scale explosion from drowning global stats
        # and prevents early critic updates from saturating all 64 Tanh units.
        self.spatial_fc = nn.Sequential(
            nn.Linear(n_flat, 128), nn.LayerNorm(128), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 + g_dim, latent_dim), nn.LayerNorm(latent_dim), nn.Tanh(),
        )
        relu_gain = math.sqrt(2.0)
        self.cnn.apply(lambda m: _ortho_init(m, gain=relu_gain))
        _ortho_init(self.spatial_fc[0], gain=relu_gain)
        _ortho_init(self.fc[0], gain=1.0)

    def forward(self, observations):
        x = self.spatial_fc(self.cnn(observations["mb"]).flatten(1))
        x = torch.cat([x, observations["global"]], dim=1)
        return self.fc(x)

