# Engineering architecture

The project uses row-stochastic matrices: P[i,j] is the probability of moving from state i to state j. A row distribution evolves as x(t+1) = x(t) P.

```mermaid
flowchart TD
    A[Graph weights / observed sequences / logits] --> B[Validation and normalization]
    B --> C[Markov public API]
    C --> D[NumPy reference]
    C --> E[Rust contiguous kernel]
    C --> F[SciPy CSR path]
    A --> G[PyTorch differentiable path]
    D --> H[Analysis and diagnostics]
    E --> H
    F --> H
    G --> I[Gradient-based learning]
    H --> J[Reports and visualization]
```

## Contracts

- NumPy is the correctness reference and the default backend.
- Rust is explicitly selectable and uses contiguous row-major storage, reusable work buffers and Rayon for sufficiently large batches. Python list conversion incurs overhead. No zero-copy or SIMD-specific guarantee is made.
- CSR avoids dense storage; it is a separate SciPy implementation, not a Rust sparse backend.
- PyTorch keeps gradients and device placement. Native CPU inference is not used in autograd.
- Stationary distribution uniqueness is checked numerically. A small fixed-point residual is not proof of mixing.
- Non-finite probabilities, negative entries, malformed shapes and negative step counts are rejected.
- Dense evolution costs O(k n²), sparse evolution O(k nnz), binary matrix powers O(n³ log k) for classical multiplication. Dense storage O(n²); trajectory history O(k n).
- Parallel batches may compete with BLAS threads. Benchmark on representative sizes before choosing a backend.

## Future work

Zero-copy NumPy buffers, native CSR, persistent Rust transition objects, sparse iterative solvers, GPU kernels and continuous-time generators are not implemented. Each needs numerical parity and workload-specific measurement.
