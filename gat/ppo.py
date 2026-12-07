"""Categorical priority selection and PPO optimization."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

MAX_NODES = 32
FEATURES = 24

def pack_graphs(graphs, device):
    return [torch.as_tensor(np.stack([g[k] for g in graphs]), device=device)
            for k in ('nodes', 'adjacency', 'active', 'choices')]


@torch.no_grad()
def act_batch(model, graphs, device, sample):
    logits, values = model(*pack_graphs(graphs, device))
    distribution = Categorical(logits=logits)
    actions = distribution.sample() if sample else logits.argmax(-1)
    return actions.cpu().numpy(), distribution.log_prob(actions).cpu().numpy(), values.cpu().numpy()


def ppo_update(model, optimizer, episodes, device, gamma=.999, lam=.95,
               epochs=4, batch_size=128, clip=.2, entropy=.01):
    rows, advantages, returns = [], [], []
    # A complete per-episode sequence avoids mixing variable-duration decisions
    # across environments. Terminal values are zero, including the native time
    # horizon: the training objective is explicitly finite-horizon.
    for sequence in episodes:
        gae, next_value = 0., 0.
        episode_adv = []
        for row in reversed(sequence):
            discount = gamma ** row['duration']
            delta = row['reward'] + discount * next_value - row['value']
            gae = delta + discount * lam * gae
            episode_adv.append(gae)
            next_value = row['value']
        episode_adv.reverse()
        rows.extend(sequence)
        advantages.extend(episode_adv)
        returns.extend(a + r['value'] for a, r in zip(episode_adv, sequence))
    if not rows:
        return {'decisions': 0, 'updates': 0}
    tensors = pack_graphs([r['graph'] for r in rows], device)
    actions = torch.tensor([r['action'] for r in rows], device=device)
    old_lp = torch.tensor([r['logprob'] for r in rows], device=device)
    targets = torch.tensor(returns, dtype=torch.float32, device=device)
    adv = torch.tensor(advantages, dtype=torch.float32, device=device)
    if len(rows) > 1:
        adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    stats = []
    for _ in range(epochs):
        for idx in torch.randperm(len(rows), device=device).split(batch_size):
            logits, values = model(*(v[idx] for v in tensors))
            distribution = Categorical(logits=logits)
            ratio = (distribution.log_prob(actions[idx])-old_lp[idx]).exp()
            policy = -torch.minimum(ratio*adv[idx], ratio.clamp(1-clip, 1+clip)*adv[idx]).mean()
            value = .5 * (values-targets[idx]).square().mean()
            loss = policy + value - entropy*distribution.entropy().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite GAT PPO loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            stats.append(float(loss.detach()))
    return {'decisions':len(rows), 'updates':len(stats), 'mean_loss':float(np.mean(stats))}


