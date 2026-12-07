"""Shared-parameter multi-agent PPO for simultaneous departure requests.

Each conflicting train samples a binary yield/request action. A centralized
critic and cooperative reward train the joint policy. The dispatcher resolves
conflicting requests and retains control of routing and movement.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli

from .architecture import AttentionLayer, FEATURES
from .ppo import pack_graphs


class MultiAgentActorCritic(nn.Module):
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
        return self.actor(x).squeeze(-1), self.critic(pooled).squeeze(-1)


@torch.no_grad()
def act_batch(model, graphs, device, sample):
    tensors = pack_graphs(graphs, device)
    logits, values = model(*tensors)
    dist = Bernoulli(logits=logits)
    actions = dist.sample() if sample else (logits >= 0).float()
    mask = tensors[3]
    actions = actions * mask
    logprob = (dist.log_prob(actions) * mask).sum(-1)
    return actions.cpu().numpy(), logprob.cpu().numpy(), values.cpu().numpy()


def resolve_requests(dispatcher, actions, entering, candidates, requests):
    """Stop yielding candidates and resolve remaining requests using fixed guards."""
    from .graph import resolve_admission
    requests = np.asarray(requests)
    if requests.shape != (32,) or not np.isin(requests, (0, 1)).all():
        raise ValueError('Expected 32 binary train requests')
    if any(requests[h] for h in range(32) if h not in candidates):
        raise ValueError('Only conflicting candidates may request admission')
    requesting = [h for h in entering if h not in candidates or requests[h]]
    result = resolve_admission(dispatcher, actions, requesting)
    for h in candidates:
        if not requests[h]:
            result[h] = 4
    return result


def ppo_update(model, optimizer, episodes, device, gamma=.999, lam=.95,
               epochs=4, batch_size=128, clip=.2, entropy=.01):
    rows, advantages, returns = [], [], []
    for sequence in episodes:
        gae, next_value, episode_adv = 0., 0., []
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
    actions = torch.as_tensor(np.stack([r['action'] for r in rows]), dtype=torch.float32, device=device)
    old_lp = torch.tensor([r['logprob'] for r in rows], device=device)
    targets = torch.tensor(returns, dtype=torch.float32, device=device)
    adv = torch.tensor(advantages, dtype=torch.float32, device=device)
    if len(rows) > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    losses = []
    for _ in range(epochs):
        for idx in torch.randperm(len(rows), device=device).split(batch_size):
            logits, values = model(*(v[idx] for v in tensors))
            dist = Bernoulli(logits=logits)
            mask = tensors[3][idx]
            joint_lp = (dist.log_prob(actions[idx]) * mask).sum(-1)
            ratio = (joint_lp - old_lp[idx]).exp()
            policy = -torch.minimum(ratio * adv[idx], ratio.clamp(1-clip, 1+clip) * adv[idx]).mean()
            value = .5 * (values - targets[idx]).square().mean()
            ent = (dist.entropy() * mask).sum(-1).mean()
            loss = policy + value - entropy * ent
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite multi-agent PPO loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return {'decisions': len(rows), 'updates': len(losses), 'mean_loss': float(np.mean(losses))}
