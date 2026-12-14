"""Two independent predictive musicians. Only the simulator owns the clean state."""

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn

from experiments.coupled_oscillators.noise_data import add_noise
from experiments.coupled_oscillators.nonlinear import DuffingSimulator

HISTORY = 8
HORIZON = 8
PRE_STEPS = 160
REHEARSAL_STEPS = 80
BATCH = 64
AUX_WEIGHT = 0.35
ROLES = (
    "a",
    "b",
    "practice",
    "extra",
    "qualification",
    "audition",
    "later",
    "later_test",
)


def generator(seed):
    return torch.Generator().manual_seed(seed)


@dataclass
class Track:
    observed: torch.Tensor
    future: torch.Tensor
    truth: torch.Tensor


def windows(observations):
    # At origin t the last accessible value is t. Target starts at t + HORIZON.
    past = observations[:, :-HORIZON].unfold(1, HISTORY, 1).transpose(-1, -2)
    future = observations[:, HISTORY - 1 + HORIZON :]
    return past.contiguous(), future.contiguous()


def track(observations, clean):
    history, future = windows(observations)
    truth = clean[:, HISTORY - 1 + HORIZON :].contiguous()
    return Track(history, future, truth)


def record(seed, role, count, coupling=0.2):
    key = 10000 * seed + 100 * ROLES.index(role)
    physics = DuffingSimulator(alpha=0.5, substeps=8, coupling=coupling)
    states = physics.trajectories(count, 64, key)
    q, v = states[..., :3], states[..., 3:]
    return track(add_noise(q, 0.09, key + 1), q), track(add_noise(v, 0.13, key + 2), v)


def examples(track):
    return track.observed.flatten(0, 1), track.future.flatten(0, 1)


def flatten_history(history):
    return history.flatten(-2)


class Musician(nn.Module):
    """Fitted input scales, a predictive bottleneck and a native observable readout."""

    def __init__(self, histories, width, seed):
        super().__init__()
        # An invertible, fixed temporal basis makes level and change easy to access.
        time = torch.arange(HISTORY, dtype=histories.dtype) + 0.5
        freq = torch.arange(HISTORY, dtype=histories.dtype)[:, None]
        basis = (math.pi / HISTORY * freq * time).cos()
        basis /= basis.norm(dim=1, keepdim=True)
        self.register_buffer("basis", basis)
        values = flatten_history(basis @ histories)
        self.register_buffer("center", values.mean(0))
        self.register_buffer("scale", values.std(0).clamp_min(1e-8))
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(
                nn.Linear(HISTORY * 3, 32), nn.Tanh(), nn.Linear(32, width)
            )
            self.readout = nn.Linear(width, 3)
        self.double()

    def encode(self, history):
        values = (flatten_history(self.basis @ history) - self.center) / self.scale
        return self.encoder(values)

    def forward(self, history):
        return self.readout(self.encode(history))


def ridge(inputs, outputs, penalty=0.0001):
    """Per-sample ridge objective with a free intercept, on all training histories."""
    values = flatten_history(inputs)
    center, offset = values.mean(0), outputs.mean(0)
    design = values - center
    gram = design.T @ design + len(values) * penalty * torch.eye(
        values.shape[1], dtype=values.dtype
    )
    weights = torch.linalg.solve(gram, design.T @ (outputs - offset))
    return lambda x: (flatten_history(x) - center) @ weights + offset


def batches(count, steps, seed):
    return torch.randint(count, (steps, BATCH), generator=generator(seed))


def teach(model, x, y, indices, target=None):
    """Rehearsal supervision reaches only the training loss. No auxiliary head is returned."""
    parameters = list(model.parameters())
    if target is not None:
        aux = nn.Linear(model.readout.in_features, 3, dtype=x.dtype)
        nn.init.zeros_(aux.weight)
        nn.init.zeros_(aux.bias)
        parameters += list(aux.parameters())
    optim = torch.optim.Adam(parameters, lr=0.003)
    for idx in indices:
        optim.zero_grad(set_to_none=True)
        code = model.encode(x[idx])
        loss = (model.readout(code) - y[idx]).square().mean()
        if target is not None:
            loss = loss + AUX_WEIGHT * (aux(code) - target[idx]).square().mean()
        loss.backward()
        optim.step()


def whiten(values):
    flat = values.reshape(-1, 3).detach()
    centered = flat - flat.mean(0)
    eigen, axes = torch.linalg.eigh(centered.T @ centered / len(flat))
    if eigen[0] < 1e-10:
        raise ValueError(f"Collapsed target before rehearsal: {eigen.tolist()}")
    return ((centered @ axes * eigen.rsqrt()) @ axes.T).detach()


def spectrum(values):
    flat = values.reshape(-1, values.shape[-1]).detach()
    s = torch.linalg.svdvals((flat - flat.mean(0)) / math.sqrt(len(flat)))
    return s.tolist()


def digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def audition(model, positions):
    """Stateless. New trajectories, causal position windows and A's own readout only."""
    return model(positions)
