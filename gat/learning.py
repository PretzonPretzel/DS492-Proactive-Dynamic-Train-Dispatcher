"""Small, explicit PyTorch implementations of the pilot's baseline algorithms."""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import random
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .environment import OBS_DIM

METHODS = ("dqn", "double_dqn", "dueling_double_dqn", "a2c", "ppo", "ippo", "mappo")
Q_METHODS = METHODS[:3]


@dataclass
class Config:
    method: str = "ppo"
    seed: int = 0
    transitions: int = 1_000_000
    validation_interval: int = 100_000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    rollout_size: int = 2048
    batch_size: int = 64
    replay_size: int = 50_000
    warmup: int = 1000
    ppo_epochs: int = 4
    clip: float = 0.2
    entropy: float = 0.01
    device: str = "auto"
    threads: int = 4


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, output_dim))


class QNetwork(nn.Module):
    def __init__(self, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.advantage = nn.Linear(128, 5)
        self.value = nn.Linear(128, 1) if dueling else None

    def forward(self, x):
        hidden = self.trunk(x)
        advantage = self.advantage(hidden)
        return self.value(hidden) + advantage - advantage.mean(-1, keepdim=True) if self.dueling else advantage


class ActorCritic(nn.Module):
    def __init__(self, centralized=False):
        super().__init__()
        self.centralized = centralized
        self.actor = mlp(OBS_DIM, 5)
        self.critic = mlp(OBS_DIM * (2 if centralized else 1), 1)

    def forward(self, local, pooled=None):
        critic_input = torch.cat((local, pooled), -1) if self.centralized else local
        return self.actor(local), self.critic(critic_input).squeeze(-1)


def masked(values, mask):
    return values.masked_fill(~mask.bool(), -1e9)


def q_targets(online, target, next_obs, next_mask, reward, terminated, gamma, double):
    """Termination suppresses bootstrap; time-limit truncation retains it."""
    with torch.no_grad():
        next_target = masked(target(next_obs), next_mask)
        if double:
            action = masked(online(next_obs), next_mask).argmax(-1, keepdim=True)
            value = next_target.gather(1, action).squeeze(1)
        else:
            value = next_target.max(-1).values
        return reward + gamma * (1-terminated.float()) * value


def advantages_by_agent(rows, gamma, lam):
    """GAE follows each train through time, never crosses episodes or train IDs."""
    advantages = np.zeros(len(rows), dtype=np.float32)
    following = {}
    for i in range(len(rows)-1, -1, -1):
        r = rows[i]
        delta = r["reward"] + gamma * (not r["terminated"]) * r["next_value"] - r["value"]
        gae = delta + gamma * lam * (not r["boundary"]) * following.get(r["handle"], 0.0)
        advantages[i] = gae
        following[r["handle"]] = gae
    return advantages


def normalize_advantages(values, handles=None):
    result = values.copy()
    groups = [np.arange(len(values))] if handles is None else [np.flatnonzero(np.asarray(handles) == h) for h in set(handles)]
    for indices in groups:
        v = values[indices]
        # A single transition should retain a learning signal.
        if len(v) > 1:
            result[indices] = (v-v.mean()) / max(float(v.std()), 1e-8)
    return result


class Replay:
    def __init__(self, size):
        self.size, self.position, self.count = size, 0, 0
        self.obs = np.zeros((size, OBS_DIM), np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.mask = np.zeros((size, 5), bool)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.terminated = np.zeros(size, bool)

    def append(self, row):
        i = self.position
        self.obs[i], self.next_obs[i], self.mask[i] = row["obs"], row["next_obs"], row["next_mask"]
        self.action[i], self.reward[i], self.terminated[i] = row["action"], row["reward"], row["terminated"]
        self.position = (i+1) % self.size
        self.count = min(self.count+1, self.size)

    def sample(self, batch, device):
        idx = np.random.randint(self.count, size=batch)
        return [torch.as_tensor(v[idx], device=device) for v in (self.obs, self.next_obs, self.mask, self.action, self.reward, self.terminated)]


class Learner:
    def __init__(self, config):
        self.config = config
        if config.method not in METHODS:
            raise ValueError(f"Unknown method: {config.method}")
        torch.set_num_threads(config.threads)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device if config.device == "auto" else config.device)
        self.is_q = config.method in Q_METHODS
        self.model = (QNetwork(config.method == "dueling_double_dqn") if self.is_q else ActorCritic(config.method == "mappo")).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.target = copy.deepcopy(self.model).eval() if self.is_q else None
        self.replay = Replay(config.replay_size) if self.is_q else None
        self.updates = 0

    def tensors(self, array):
        return torch.as_tensor(np.asarray(array), device=self.device)

    @torch.no_grad()
    def act(self, observations, masks, pool, explore=False, transitions=0):
        obs = self.tensors(observations)
        mask = self.tensors(masks)
        if self.is_q:
            actions = masked(self.model(obs), mask).argmax(-1).cpu().numpy()
            if explore:
                epsilon = max(0.05, 1 - 0.95 * transitions / max(self.config.transitions * 0.5, 1))
                for i in range(len(actions)):
                    if np.random.random() < epsilon:
                        actions[i] = np.random.choice(np.flatnonzero(masks[i]))
            return actions, np.zeros(len(actions)), np.zeros(len(actions))
        logits, values = self.model(obs, self.tensors(pool))
        distribution = Categorical(logits=masked(logits, mask))
        actions = distribution.sample() if explore else distribution.logits.argmax(-1)
        return actions.cpu().numpy(), distribution.log_prob(actions).cpu().numpy(), values.cpu().numpy()

    @torch.no_grad()
    def values(self, observations, pool):
        if self.is_q:
            return np.zeros(len(observations))
        return self.model(self.tensors(observations), self.tensors(pool))[1].cpu().numpy()

    def learn_q(self):
        c = self.config
        if self.replay.count < max(c.batch_size, c.warmup):
            return None
        obs, next_obs, mask, action, reward, terminated = self.replay.sample(c.batch_size, self.device)
        target = q_targets(self.model, self.target, next_obs, mask, reward, terminated, c.gamma, c.method != "dqn")
        loss = nn.functional.smooth_l1_loss(self.model(obs).gather(1, action[:, None]).squeeze(1), target)
        self._optimize(loss)
        if self.updates % 250 == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.detach())

    def learn_actor(self, rows):
        if not rows:
            return None
        c = self.config
        adv = advantages_by_agent(rows, c.gamma, c.gae_lambda)
        returns = self.tensors(adv + np.asarray([r["value"] for r in rows], np.float32))
        norm = normalize_advantages(adv, [r["handle"] for r in rows] if c.method == "ippo" else None)
        advantages = self.tensors(norm)
        obs, pool, mask = [self.tensors([r[key] for r in rows]) for key in ("obs", "pool", "mask")]
        actions = self.tensors([r["action"] for r in rows]).long()
        old_logprob = self.tensors([r["logprob"] for r in rows])
        epochs = 1 if c.method == "a2c" else c.ppo_epochs
        losses = []
        # A2C is one synchronous full-rollout update; PPO uses shuffled minibatches.
        batch = len(rows) if c.method == "a2c" else c.batch_size
        for _ in range(epochs):
            order = np.random.permutation(len(rows))
            for start in range(0, len(rows), batch):
                idx = self.tensors(order[start:start+batch]).long()
                logits, value = self.model(obs[idx], pool[idx])
                distribution = Categorical(logits=masked(logits, mask[idx]))
                logprob = distribution.log_prob(actions[idx])
                if c.method == "a2c":
                    policy_loss = -(logprob * advantages[idx]).mean()
                else:
                    ratio = (logprob - old_logprob[idx]).exp()
                    policy_loss = -torch.minimum(ratio * advantages[idx], ratio.clamp(1-c.clip, 1+c.clip) * advantages[idx]).mean()
                loss = policy_loss + 0.5 * nn.functional.mse_loss(value, returns[idx]) - c.entropy * distribution.entropy().mean()
                self._optimize(loss)
                losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def _optimize(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        self.updates += 1

    def save(self, path, state, resumable=False):
        from pathlib import Path
        path = Path(path)
        payload = {"format": 1, "config": asdict(self.config), "model": self.model.state_dict(),
                   "state": state, "resumable": resumable, "obs_dim": OBS_DIM}
        if resumable:
            payload.update(optimizer=self.optimizer.state_dict(), updates=self.updates,
                target=self.target.state_dict() if self.is_q else None, replay=self.replay,
                python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, resume=False, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["format"] != 1 or payload["obs_dim"] != OBS_DIM:
            raise ValueError("Incompatible checkpoint")
        config = Config(**payload["config"])
        config.device = device
        learner = cls(config)
        learner.model.load_state_dict(payload["model"])
        if resume:
            if not payload["resumable"]:
                raise ValueError("This inference checkpoint cannot resume training")
            learner.optimizer.load_state_dict(payload["optimizer"])
            learner.updates = payload["updates"]
            if learner.is_q:
                learner.target.load_state_dict(payload["target"])
                learner.replay = payload["replay"]
            random.setstate(payload["python_rng"])
            np.random.set_state(payload["numpy_rng"])
            torch.set_rng_state(payload["torch_rng"])
            if payload["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(payload["cuda_rng"])
        learner.model.train(resume)
        return learner, payload["state"]
