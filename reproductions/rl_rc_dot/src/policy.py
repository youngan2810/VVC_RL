"""Custom feature extractor for RL-RC-DoT (paper appendix 7.1.2).

per-MB statistics -> 3 conv layers -> flatten -> spatial FC/ReLU -> concat
global stats -> FC/Tanh -> 64-dim latent (Figure 7). Actor (Gaussian mean) and critic are linear heads
on this latent via Stable-Baselines3's ActorCriticPolicy.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class StatsCNNExtractor(BaseFeaturesExtractor):
    """CNN over per-MB maps + concat global stats -> 64-dim latent."""

    def __init__(self, observation_space, latent_dim=64):
        super().__init__(observation_space, features_dim=latent_dim)
        c, mb_h, mb_w = observation_space.spaces["mb"].shape
        g_dim = observation_space.spaces["global"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=1, padding=1), nn.ReLU(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, mb_h, mb_w)).flatten(1).shape[1]
        # Figure 7: spatial FC BEFORE fusion; shared FC uses Tanh.
        # Spatial width 128 is a declared reproduction choice, not published.
        self.spatial_fc = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(128 + g_dim, latent_dim), nn.Tanh())

    def forward(self, observations):
        x = self.spatial_fc(self.cnn(observations["mb"]).flatten(1))
        x = torch.cat([x, observations["global"]], dim=1)
        return self.fc(x)

