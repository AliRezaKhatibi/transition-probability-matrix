# Transition probability matrices and Markov chains

A reproducible example of a random walk on an undirected 16-vertex graph with self-loops. The notebook constructs the original 40-edge graph in code and computes the transition matrix, distributions after matrix powers, and an approximately stationary distribution.

## Run locally

```bash
python -m pip install numpy pandas matplotlib jupyter
jupyter notebook
```

Open [p_k_1_train.ipynb](p_k_1_train.ipynb) from the repository root. No external graph file is required.

## Reusable functions

```python
from markov import transition_matrix, distribution_after, iterate_distribution

P = transition_matrix(["a", "b"], [("a", "a"), ("a", "b")])
p = distribution_after(P, [1, 0], 10)
p, steps, approximately_stationary = iterate_distribution(P, [1, 0])
```

Each adjacency row is normalized to sum to one. Self-loops count as one destination, duplicate edges are ignored, and isolated nodes are absorbing. Distributions use the row-vector convention. The iteration checks an unrounded L1 residual and has a finite step limit; a stationary distribution does not imply convergence from every starting state.

## Tests

```bash
python -m unittest -v test_markov
```

The tests cover path/cycle graphs, arbitrary labels, isolated vertices, self-loops, the original example's analytical stationary distribution, a periodic counterexample, powers and invalid inputs.
