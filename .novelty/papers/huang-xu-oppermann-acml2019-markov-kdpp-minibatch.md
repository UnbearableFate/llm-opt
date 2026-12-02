# Efficient Diversified Mini-Batch Selection using Variable High-layer Features
- Authors: Wanming Huang, Richard Yi Da Xu, Ian Oppermann
- Link: https://proceedings.mlr.press/v101/huang19b.html (ACML 2019, PMLR 101:300-315)
- First public: 2019-11 (ACML 2019, 17-19 November 2019); version checked: PMLR PDF
- Access: full text
- Verified on: 2026-11-30
## Evidence by claim
- [C3.1] Sec. 3.1 (FULL-MARKOV-DPP): "FULL-SINGLE-DPP only provides samples with diversities within a single iteration. However, diversities are also needed between consecutive iterations." - explicit cross-iteration repulsion: batch S_i is sampled by a Markov k-DPP conditioned on previous batches {S_t<i} (Algorithm 2).
- [C3.2] Abstract / Sec. 3: DPP Gram matrix is built from higher-layer network features recomputed each iteration on a uniformly drawn candidate subset - features, not per-example gradients, drive the repulsion.
- [C3.1] Sec. 3.1.4-3.2: variance-reduction argument is inherited from Zhang et al. (2017) ("The same proof can be easily applied to our proposed method"); no analysis of temporal noise correlation; experiments on small image classification sets (MNIST subset, Stanford Dogs, Caltech 101 etc.), multi-epoch; no language model.
