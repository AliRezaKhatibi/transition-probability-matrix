"""Sparse CPU evolution without dense matrix materialization."""
import numpy as np
from .core import distribution, steps_int

def evolve_csr(matrix, initial, steps):
    from scipy.sparse import csr_matrix
    p = csr_matrix(matrix, dtype=np.float64)
    if p.shape[0] != p.shape[1] or not p.shape[0]:
        raise ValueError("expected a nonempty square matrix")
    if np.any(p.data < 0) or not np.isfinite(p.data).all():
        raise ValueError("invalid sparse probabilities")
    if not np.allclose(np.asarray(p.sum(axis=1)).ravel(), 1, atol=1e-10, rtol=0):
        raise ValueError("rows must sum to one")
    x = distribution(initial, p.shape[0])
    pt = p.T.tocsr()
    for _ in range(steps_int(steps)):
        x = pt @ x
    return x
