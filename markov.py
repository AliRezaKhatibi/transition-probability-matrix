"""Finite Markov chains for unweighted undirected graphs."""

import numpy as np


def transition_matrix(nodes, edges):
    """Return a row-stochastic matrix in the given node order.

    Duplicate edges are ignored. A self-loop is one possible destination.
    Isolated nodes are made absorbing; unknown endpoints are rejected.
    """
    nodes = tuple(nodes)
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("Provide a nonempty sequence of unique nodes")
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=float)
    for u, v in edges:
        if u not in index or v not in index:
            raise ValueError("Edge endpoint is not in nodes")
        i, j = index[u], index[v]
        adjacency[i, j] = adjacency[j, i] = 1.0
    isolated = np.flatnonzero(adjacency.sum(axis=1) == 0)
    adjacency[isolated, isolated] = 1.0
    return adjacency / adjacency.sum(axis=1, keepdims=True)


def validate_distribution(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("Expected a finite nonnegative probability vector")
    if not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Probabilities must sum to one")
    return p


def validate_transition(P):
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] == 0 or P.shape[0] != P.shape[1]:
        raise ValueError("Expected a nonempty square transition matrix")
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Transition probabilities must be finite and nonnegative")
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Transition rows must sum to one")
    return P


def distribution_after(P, p0, steps):
    """Compute p0 P**steps using a row-vector convention."""
    P, p0 = validate_transition(P), validate_distribution(p0)
    if len(p0) != len(P):
        raise ValueError("Distribution length must match transition matrix")
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    return p0 @ np.linalg.matrix_power(P, steps)


def iterate_distribution(P, p0, *, tol=1e-10, max_steps=10000):
    """Return (distribution, steps, approximately_stationary).

    The stopping test is the L1 residual ||pP - p||, without rounding.
    A small residual does not prove convergence for every initial distribution.
    Periodic chains may exhaust max_steps instead of stabilizing.
    """
    P, p = validate_transition(P), validate_distribution(p0).copy()
    if len(p) != len(P):
        raise ValueError("Distribution length must match transition matrix")
    if not np.isfinite(tol) or not 0 < tol < 1:
        raise ValueError("tol must be between zero and one")
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    for step in range(max_steps + 1):
        next_p = p @ P
        if np.linalg.norm(next_p - p, ord=1) <= tol:
            return p, step, True
        if step < max_steps:
            p = next_p
    return p, max_steps, False
