# Research and applications reading map

Selected sources checked on 2026-12-01; this is a curated map, not an exhaustive systematic review or a claim that the newest paper has been implemented.

| Source | Status | Relevance |
|---|---|---|
| Klicpera et al., Predict then Propagate (2019), https://arxiv.org/abs/1810.05997 | ICLR 2019 | Personalized PageRank inspired neural graph propagation. |
| Austin et al., Structured Denoising Diffusion Models in Discrete State-Spaces (2021), https://arxiv.org/abs/2107.03006 | NeurIPS 2021 | Structured categorical corruption kernels. |
| Discrete Markov Bridge (2025), https://arxiv.org/abs/2505.19752 | Preprint reference | Learnable transition-rate structure in discrete diffusion. |
| Foundations of Diffusion Models in General State Spaces (2025), https://arxiv.org/abs/2512.05092 | Preprint reference | Unifies discrete-time kernels and continuous-time generators. |
| Discrete-time neural Markov models (2026), https://doi.org/10.1186/s12874-026-02769-5 | Journal article | Covariate-dependent neural transition probabilities. |
| Efficient Sampling with Discrete Diffusion Models: Sharp and Adaptive Guarantees (2026), https://arxiv.org/abs/2602.15008 | Preprint reference | Sampling efficiency for CTMC diffusion. |
| Neural Continuous-Time Markov Chain (2026), https://arxiv.org/abs/2604.15694 | Preprint reference | Separates jump timing from destination probabilities. |
| On the Error-Correcting Effects of Stochasticity in Discrete Diffusion (2026), https://arxiv.org/abs/2605.26582 | Preprint reference | Studies stochasticity during discrete diffusion sampling. |
| Discrete Diffusion Models: A Unified Framework from Tokenization to Generation (2026), https://arxiv.org/abs/2607.13431 | Preprint reference | Connects categorical transition and masking formulations. |

## Application map

- Graph learning: row-normalized feature diffusion; compare with symmetric normalization and APPNP separately.
- Deep learning: row-wise softmax on logits gives trainable stochastic operators; gradients flow through repeated products.
- Discrete generative models: forward categorical corruption with time-dependent kernels; full reverse training and sampling remain future work.
- Reinforcement learning: estimate P(s'|s,a) per action, then construct the policy-induced chain. The current estimator handles one chain at a time.
- Reliability: absorbing failure states and expected time to absorption.
- Ranking: damped graph random walks and personalized restart.
- Hidden Markov models: transition kernels combine with emission likelihoods; forward/backward inference is not yet implemented.
- Continuous-time Markov chains: generator Q has nonnegative off-diagonals and zero row sums; exp(tQ) is a transition kernel. CTMC solvers are not implemented.

## Research protocol

For every proposed new operator, define assumptions and exact baseline, separate train/validation/test sequences, measure held-out negative log likelihood and calibration when applicable, test mass conservation and stationary residuals, and report hardware, versions, seeds and variability. Never present toy examples as reproduction of a paper.
