"""Differentiable operators; no NumPy/Rust conversion in autograd paths."""
from .core import steps_int

def transition_from_logits(logits):
    import torch
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2] or logits.shape[-1] == 0:
        raise ValueError("expected (..., N, N) logits")
    return torch.softmax(logits, dim=-1)

def propagate(initial, transition, steps):
    x = initial
    for _ in range(steps_int(steps)):
        x = (x.unsqueeze(-2) @ transition).squeeze(-2)
    return x

def graph_diffusion(features, transition, steps, *, restart=0.1):
    """Row-normalized message averaging, not exact APPNP reproduction."""
    if not 0 <= restart <= 1:
        raise ValueError("restart must be in [0, 1]")
    h = features
    for _ in range(steps_int(steps)):
        h = (1-restart) * (transition @ h) + restart * features
    return h
