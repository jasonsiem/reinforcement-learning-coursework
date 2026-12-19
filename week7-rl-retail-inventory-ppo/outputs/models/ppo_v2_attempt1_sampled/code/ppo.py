"""PPO with Lagrangian fairness constraints (PPO-Lagrangian), PyTorch.

One actor-critic network is shared by all six stores (parameter sharing): every store is one "agent"
row in the batch, and the store-size / small-store features tell the policy which store it is.

Actor : obs(17) -> 64 -> 64 -> mean of a 2-D Gaussian (residual on base-stock, supplier-B share)
        last layer initialised near zero => the untrained policy IS tuned base-stock (behaviour-cloning
        warm start for free).
Critic: obs(17) -> 64 -> 64 -> V(s)

Constraints (Week 6 plan), handled with Lagrange multipliers that rise while a constraint is violated:
  per-store fill >= 97%          lambda_fill[i] * (sold - 0.97 * demand)
  chain supplier-B share >= 15%   lambda_B * (qB - 0.15 * (qA + qB))
Plus the fixed fairness weight: a lost sale at a small store counts up to 2x.
"""
import numpy as np
import torch
import torch.nn as nn

from inventory_env import B_FLOOR, COST, FILL_FLOOR, STORES


def mlp(i, o, h, out_gain):
    layers = [nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o)]
    for k, l in enumerate([x for x in layers if isinstance(x, nn.Linear)]):
        nn.init.orthogonal_(l.weight, gain=(np.sqrt(2) if k < 2 else out_gain))
        nn.init.zeros_(l.bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim=2, hidden=64, log_std_init=-1.2):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim, hidden, 0.01)
        self.v = mlp(obs_dim, 1, hidden, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def dist(self, obs):
        mean = self.pi(obs)
        return torch.distributions.Normal(mean, self.log_std.clamp(-4, 1).exp())

    def value(self, obs):
        return self.v(obs).squeeze(-1)


class RewardShaper:
    """Turns simulator costs into the training reward. cost-only (v1) or fairness-constrained (v2)."""

    def __init__(self, fairness, scale=1e-3, lambda_lr=20.0, lambda_max=20.0):
        mu = np.array([s[1] for s in STORES], float)
        self.fair = fairness
        self.w_short = np.clip(mu.mean() / mu, 1.0, 2.0) if fairness else np.ones(len(mu))
        self.scale, self.lr, self.max = scale, lambda_lr, lambda_max
        self.lam_fill = np.zeros(len(mu))
        self.lam_B = 0.0

    def reward(self, out):
        r = -(out["cost"] + (self.w_short - 1) * COST["short"] * out["lost"])
        if self.fair:
            r = r + self.lam_fill * (out["sold"] - FILL_FLOOR * out["demand"])
            r = r + self.lam_B * (out["qB"] - B_FLOOR * (out["qA"] + out["qB"]))
        return r * self.scale

    def update(self, fill_by_store, b_share):
        """Dual ascent: raise a multiplier while its constraint is violated, relax it (to 0) when satisfied."""
        if not self.fair:
            return
        self.lam_fill = np.clip(self.lam_fill + self.lr * (FILL_FLOOR - fill_by_store), 0, self.max)
        self.lam_B = float(np.clip(self.lam_B + self.lr * (B_FLOOR - b_share), 0, self.max))


def gae(rew, val, gamma, lam):
    """rew, val: (T, B). Finite 52-week horizon: the episode ends, no bootstrap after the last week."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    last = 0.0
    for t in reversed(range(T)):
        nv = val[t + 1] if t + 1 < T else 0.0
        delta = rew[t] + gamma * nv - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val


def ppo_update(model, opt, obs, act, logp_old, adv, ret, clip=0.2, epochs=8, minibatch=4096, vf_coef=0.5,
               ent_coef=0.0, max_grad=0.5, generator=None):
    obs, act = torch.as_tensor(obs), torch.as_tensor(act)
    logp_old, adv, ret = (torch.as_tensor(x, dtype=torch.float32) for x in (logp_old, adv, ret))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    N = obs.shape[0]
    stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)
    count = 0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=generator)
        for s in range(0, N, minibatch):
            idx = perm[s:s + minibatch]
            d = model.dist(obs[idx])
            logp = d.log_prob(act[idx]).sum(-1)
            ratio = (logp - logp_old[idx]).exp()
            a = adv[idx]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            v_loss = ((model.value(obs[idx]) - ret[idx]) ** 2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += (logp_old[idx] - logp).mean().item()
                stats["clip_frac"] += ((ratio - 1).abs() > clip).float().mean().item()
            count += 1
    return {k: v / max(count, 1) for k, v in stats.items()}
