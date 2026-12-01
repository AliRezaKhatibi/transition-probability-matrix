"""Estimation and special finite-chain operators."""
import numpy as np
from .core import validate, from_weights, distribution, steps_int, iterate

def estimate(sequences, n_states, *, smoothing=0.0, dangling="self"):
    n = steps_int(n_states)
    if n == 0 or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("invalid state count or smoothing")
    counts = np.full((n, n), smoothing, dtype=float)
    for sequence in sequences:
        states = [steps_int(s) for s in sequence]
        if any(s >= n for s in states):
            raise ValueError("state out of range")
        for a, b in zip(states, states[1:]):
            counts[a, b] += 1
    return from_weights(counts, dangling), counts

def pagerank(weights, *, damping=0.85, personalization=None):
    if not 0 <= damping < 1:
        raise ValueError("damping must be in [0, 1)")
    p = from_weights(weights, "uniform")
    v = np.ones(len(p)) / len(p) if personalization is None else distribution(personalization, len(p))
    return iterate(damping * p + (1-damping) * v[None, :], v)

def absorbing(matrix, absorbing_states):
    """Return transient indices, expected absorption times and probabilities."""
    p = validate(matrix)
    states = sorted(set(steps_int(s) for s in absorbing_states))
    if not states or any(s >= len(p) for s in states):
        raise ValueError("invalid absorbing states")
    for s in states:
        target = np.eye(len(p))[s]
        if not np.array_equal(p[s], target):
            raise ValueError("selected states must be absorbing")
    transient = [i for i in range(len(p)) if i not in states]
    q = p[np.ix_(transient, transient)]
    r = p[np.ix_(transient, states)]
    if not transient:
        return transient, np.empty(0), np.empty((0, len(states)))
    if np.max(np.abs(np.linalg.eigvals(q))) >= 1 - 1e-12:
        raise ValueError("absorption is not guaranteed or numerically resolvable")
    a = np.eye(len(q)) - q
    return transient, np.linalg.solve(a, np.ones(len(q))), np.linalg.solve(a, r)

def simulate(matrix, initial, steps, *, seed=42):
    p = validate(matrix)
    rng = np.random.default_rng(seed)
    current = rng.choice(len(p), p=distribution(initial, len(p)))
    path = [int(current)]
    for _ in range(steps_int(steps)):
        current = rng.choice(len(p), p=p[current] / p[current].sum())
        path.append(int(current))
    return np.asarray(path)
