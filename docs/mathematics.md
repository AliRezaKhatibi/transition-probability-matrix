# Mathematical foundations

For a finite chain with n states, P[i,j] >= 0 and sum_j P[i,j] = 1. The Chapman–Kolmogorov identity gives the k-step kernel P^k, and a row distribution x evolves as xP^k. P^0 is the identity.

## Worked two-state chain

P = [[0.8, 0.2], [0.3, 0.7]]. Starting at state A, the first two distributions are (0.8, 0.2) and (0.7, 0.3). The stationary equation pi P = pi gives 0.2 pi_A = 0.3 pi_B; with unit mass, pi = (0.6, 0.4). The non-unit eigenvalue is 0.5, so x_A(t) = 0.6 + 0.4(0.5)^t from A.

## Distinguish existence, uniqueness and convergence

Every finite stochastic matrix admits a stationary distribution. Irreducibility implies uniqueness, but irreducibility is not necessary for uniqueness. Irreducibility and aperiodicity together guarantee convergence from every initial distribution. The alternating chain [[0,1],[1,0]] has a unique stationary distribution but its point-mass iterates oscillate. The identity matrix has infinitely many stationary distributions. Do not equate P^k with a limiting kernel without checking the assumptions.

## Estimation

From observed sequences, count transitions N[i,j]. With additive smoothing alpha, estimate P[i,j]=(N[i,j]+alpha)/(sum_j N[i,j]+n alpha). Never count a transition between separate sequences. Zero-count rows require an explicit policy.

## Absorption

Reorder transient and absorbing states so P=[[Q,R],[0,I]]. If all transient states are absorbed almost surely, F=(I-Q)^(-1). Expected times are F1 and absorption probabilities FR. Compute linear solves rather than explicit inverse.

## Graphs

For nonnegative adjacency A, row-normalize to P. A zero-outdegree node needs a policy; a self-loop makes it absorbing, while uniform redistribution is appropriate in some ranking models. An undirected connected weighted graph has stationary mass proportional to weighted degree. Self-loops or laziness can remove periodicity.

## Legacy notebook migration

The historical version relied on a local Windows edge-list path, fixed the dimension at 16, used degree-specific denominators and compared rounded iterates. The current notebook imports `original_graph`, `graph_transition` and `convergence_report` from `examples/legacy_markov.py`, uses generated state labels and checks row sums. The bundled 16-node graph is a reconstruction of the original experiment; it does not establish that the original external source file is available. The new API uses explicit state indexing, normalized weights and residual checks.
