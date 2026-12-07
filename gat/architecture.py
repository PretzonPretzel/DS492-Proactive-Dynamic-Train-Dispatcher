"""Graph-attention actor and critic."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

MAX_NODES = 32
FEATURES = 24

class AttentionLayer(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        self.heads, self.depth = heads, width // heads
        self.project = nn.Linear(width, width, bias=False)
        self.source = nn.Parameter(torch.empty(heads, self.depth))
        self.target = nn.Parameter(torch.empty(heads, self.depth))
        self.norm = nn.LayerNorm(width)
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.target)

    def forward(self, x, adjacency):
        b, n, _ = x.shape
        z = self.project(x).view(b, n, self.heads, self.depth)
        source = (z * self.source).sum(-1).transpose(1, 2)
        target = (z * self.target).sum(-1).transpose(1, 2)
        scores = nn.functional.leaky_relu(source.unsqueeze(-1) + target.unsqueeze(-2), .2)
        scores = scores.masked_fill(~adjacency[:, None], -1e9)
        weights = scores.softmax(-1)
        messages = torch.einsum('bhij,bjhd->bihd', weights, z).reshape(b, n, -1)
        return self.norm(x + nn.functional.elu(messages))


class GraphActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh())
        self.layers = nn.ModuleList([AttentionLayer(), AttentionLayer()])
        self.actor = nn.Linear(64, 1)
        self.critic = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, nodes, adjacency, active, choices):
        x = self.encode(nodes)
        for layer in self.layers:
            x = layer(x, adjacency)
        pooled = (x * active.unsqueeze(-1)).sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        logits = self.actor(x).squeeze(-1).masked_fill(~choices, -1e9)
        return logits, self.critic(pooled).squeeze(-1)


