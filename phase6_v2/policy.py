"""One shared temporal graph actor and a centralized value-normalized critic."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .features import ambulance_dim

WIDTH = 128


def configure_precision():
    # Keep recurrence, graph attention and value baselines in real FP32 on Ampere+.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)


def batch(frames, device):
    """Pack observations in time-major order. Keep all ambulance records."""
    x, ids, a, masks = [], [], [], []
    for k, (obs, records, mask) in enumerate(frames):
        x.append(obs)
        masks.append(mask)
        for j, item in records:
            ids.append(6*k + j)
            a.append(item)
    return (torch.as_tensor(np.stack(x), device=device),
            torch.as_tensor(np.asarray(a, dtype=np.float32).reshape(-1, ambulance_dim()), device=device),
            torch.tensor(ids, dtype=torch.long, device=device),
            torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device))


class CooperativeMAPPO(nn.Module):
    def __init__(self, features, edges):
        super().__init__()
        self.register_buffer("exclude", ~torch.tensor(edges, dtype=torch.bool))
        self.register_buffer("mu", torch.zeros(()))
        self.register_buffer("sigma", torch.ones(()))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.local = nn.Sequential(nn.Linear(features, 192), nn.LayerNorm(192), nn.SiLU())
        self.ambulance = nn.Sequential(nn.Linear(ambulance_dim(), 64), nn.LayerNorm(64), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(257, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.graph = nn.MultiheadAttention(WIDTH, num_heads=4, dropout=0., batch_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.memory = nn.GRU(WIDTH, WIDTH)
        self.actor = nn.Linear(WIDTH, 24)
        self.central = nn.Sequential(nn.Linear(WIDTH * 6, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.value = nn.Linear(WIDTH * 2, 1)

    def forward(self, pack, hidden):
        x, amb, ids, legal = pack
        b = hidden.shape[1] // 6
        t = x.shape[0] // b
        sums = x.new_zeros((t*b*6, 64))
        counts = x.new_zeros((t*b*6, 1))
        if len(ids):
            sums.index_add_(0, ids, self.ambulance(amb))
            counts.index_add_(0, ids, x.new_ones((len(ids), 1)))
        pooled = torch.cat((sums / counts.clamp_min(1.), counts.log1p()), -1)
        z = self.mix(torch.cat((self.local(x), pooled.reshape(t*b, 6, 65)), -1))
        msg = self.graph(z, z, z, attn_mask=self.exclude, need_weights=False)[0]
        out, h = self.memory(self.norm(z + msg).reshape(t, b*6, WIDTH), hidden)
        y = out.reshape(t*b, 6, WIDTH)
        global_state = self.central(y.flatten(1)).unsqueeze(1).expand_as(y)
        v = self.value(torch.cat((y, global_state), -1)).squeeze(-1)
        # Empty rows are forced holds. A finite dummy distribution prevents NaNs.
        # Callers translate these to None and exclude their policy loss.
        permitted = legal.clone()
        permitted[..., 8] |= ~legal.any(-1)
        logits = self.actor(y).masked_fill(~permitted, -torch.inf)
        return Categorical(logits=logits, validate_args=False), v, h

    @torch.no_grad()
    def rescale_value(self, returns):
        """PopArt output transformation keeps denormalized predictions unchanged."""
        n = returns.numel()
        w = (n / (self.count + n)).float()
        mean = returns.mean()
        var = returns.var(unbiased=False)
        mu = self.mu.lerp(mean, w)
        sigma = ((1-w)*self.sigma.square() + w*var +
                 w*(1-w)*(self.mu-mean).square()).clamp_min(1e-4).sqrt()
        self.value.weight.mul_(self.sigma / sigma)
        self.value.bias.mul_(self.sigma).add_(self.mu - mu).div_(sigma)
        self.mu.copy_(mu)
        self.sigma.copy_(sigma)
        self.count.add_(n)


def choose(model, frames, hidden, greedy):
    with torch.no_grad():
        inputs = batch(frames, hidden.device)
        dist, normalized, hidden = model(inputs, hidden)
        values = normalized * model.sigma + model.mu
        actions = dist.logits.argmax(-1) if greedy else dist.sample()
        logs = dist.log_prob(actions)
        commands = torch.where(inputs[-1].any(-1), actions, -1).cpu().numpy()
        return commands, logs, values, hidden


def advantages(rewards, values, bootstrap, gamma=.995, lam=.95):
    """3600s horizon is a time-limit truncation, no within-rollout resets."""
    delta = rewards + gamma*torch.cat((values[1:], bootstrap[None])) - values
    adv = torch.empty_like(delta)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        carry = delta[t] + gamma*lam*carry
        adv[t] = carry
    return adv, adv + values


def objective(model, inputs, initial, actions, previous, adv, targets, active):
    dist, prediction, _ = model(inputs, initial)
    # Forced outcomes have no policy likelihood. Keep the critic supervised.
    ratio = (dist.log_prob(actions.clamp_min(0)) - previous).exp()
    clipped = torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2))
    norm = active.sum().clamp_min(1)
    actor = -(clipped*active).sum() / norm
    entropy = (dist.entropy()*active).sum() / norm
    critic = (prediction - (targets-model.mu)/model.sigma).square().mean()
    return actor + .5*critic - .01*entropy


def optimize(model, optimizer, data, device):
    """Truncated BPTT on contiguous sequences with stored initial states and masks."""
    frames, hidden, actions, old_log, values, rewards, bootstrap, valid = data
    steps, workers, _ = values.shape
    length = 30
    if steps != 720 or not valid.any():
        raise RuntimeError("Full episodes and genuine policy decisions required")
    adv, targets = advantages(rewards, values, bootstrap)
    real = adv[valid]
    adv = (adv-real.mean()) / real.std(unbiased=False).clamp_min(1e-6)
    model.rescale_value(targets)
    chunks = [(t,b) for t in range(0, steps, length) for b in range(workers)]
    losses = []
    for _ in range(4):
        for group in torch.randperm(len(chunks)).split(8):
            chosen = [chunks[i] for i in group.tolist()]
            seq = [(t+k,b) for k in range(length) for t,b in chosen]
            idx = tuple(torch.tensor(v, device=device) for v in zip(*seq))
            h = torch.cat([hidden[t][:,b*6:b*6+6] for t,b in chosen], dim=1)
            inputs = batch([frames[t][b] for t,b in seq], device)
            loss = objective(model, inputs, h, actions[idx], old_log[idx],
                             adv[idx], targets[idx], valid[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
    return torch.stack(losses).mean().item(), len(losses)
