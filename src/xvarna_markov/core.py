"""Finite discrete-time Markov chains using row distributions."""
from dataclasses import dataclass
import operator
import numpy as np

def steps_int(steps):
    if isinstance(steps, (bool, np.bool_)):
        raise ValueError("steps must be a nonnegative integer")
    n = operator.index(steps)
    if n < 0:
        raise ValueError("steps must be nonnegative")
    return n

def validate(matrix):
    p = np.asarray(matrix, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or not p.shape[0]:
        raise ValueError("expected a nonempty square matrix")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError("each row must sum to one")
    return p.copy()

def distribution(values, n):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("invalid initial distribution")
    if not np.isclose(x.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError("initial mass must equal one")
    return x.copy()

def from_weights(weights, dangling="self"):
    a = np.asarray(weights, dtype=np.float64).copy()
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.shape[0]:
        raise ValueError("expected a nonempty square weight matrix")
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("weights must be finite and nonnegative")
    if dangling not in {"self", "uniform", "error"}:
        raise ValueError("invalid dangling policy")
    scale = a.max(axis=1)
    empty = scale == 0
    if empty.any():
        if dangling == "error":
            raise ValueError("zero-weight row")
        if dangling == "uniform":
            a[empty] = 1
        else:
            ids = np.flatnonzero(empty)
            a[ids, ids] = 1
    a /= a.max(axis=1, keepdims=True)
    return validate(a / a.sum(axis=1, keepdims=True))

def power(matrix, steps):
    return np.linalg.matrix_power(validate(matrix), steps_int(steps))

def stationary(matrix):
    """Return a unique stationary distribution; reject nonuniqueness."""
    p = validate(matrix)
    n = len(p)
    a = np.vstack((p.T - np.eye(n), np.ones(n)))
    b = np.r_[np.zeros(n), 1.]
    x, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != n:
        raise ValueError("stationary distribution is not numerically unique")
    if np.min(x) < -1e-9 or np.linalg.norm(x @ p - x, 1) > 1e-8:
        raise ArithmeticError("stationary solve failed residual check")
    x = np.maximum(x, 0)
    return x / x.sum()

@dataclass(frozen=True)
class IterationResult:
    distribution: np.ndarray
    iterations: int
    residual: float
    converged: bool

def iterate(matrix, initial, *, tolerance=1e-10, max_steps=10000):
    """Residual-based fixed-point iteration; not a uniqueness certificate."""
    p = validate(matrix)
    x = distribution(initial, len(p))
    n = steps_int(max_steps)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    for k in range(n + 1):
        next_x = x @ p
        residual = float(np.linalg.norm(next_x - x, 1))
        if residual <= tolerance or k == n:
            return IterationResult(x, k, residual, residual <= tolerance)
        x = next_x

def trajectory(matrix, initial, steps):
    p = validate(matrix)
    x = distribution(initial, len(p))
    out = [x.copy()]
    for _ in range(steps_int(steps)):
        x = x @ p
        out.append(x.copy())
    return np.stack(out)
