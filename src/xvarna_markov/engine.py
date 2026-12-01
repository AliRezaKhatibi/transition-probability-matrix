"""Backend dispatch: native kernel optional, NumPy always available."""
import numpy as np
from .core import validate, distribution, steps_int
try:
    import _xvarna_markov_native as native
except ImportError:
    native = None

def available_backends():
    return ("numpy", "rust") if native is not None else ("numpy",)

def evolve(matrix, initial, steps, *, backend="auto"):
    p = validate(matrix)
    x = distribution(initial, len(p))
    n = steps_int(steps)
    if backend not in {"auto", "numpy", "rust"}:
        raise ValueError("unknown backend")
    if backend == "rust" and native is None:
        raise RuntimeError("Rust extension unavailable; install native/")
    # Auto deliberately uses the vectorized NumPy reference until benchmarks
    # establish workload-specific crossover points.
    if backend == "rust":
        return np.asarray(native.evolve(p.tolist(), x.tolist(), n))
    for _ in range(n):
        x = x @ p
    return x

def batch_step(matrix, batch, *, backend="auto"):
    p = validate(matrix)
    b = np.asarray(batch, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != len(p):
        raise ValueError("expected batch shape (B, N)")
    for row in b:
        distribution(row, len(p))
    if backend not in {"auto", "numpy", "rust"}:
        raise ValueError("unknown backend")
    if backend == "rust":
        if native is None:
            raise RuntimeError("Rust extension unavailable")
        return np.asarray(native.batch_step(p.tolist(), b.tolist())).reshape(b.shape)
    return b @ p
