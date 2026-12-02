# Deterministic Mini-batch Sequencing for Training Deep Neural Networks
- Authors: Subhankar Banerjee, Shayok Chakraborty
- Link: https://cdn.aaai.org/ojs/16831/16831-13-20325-1-2-20210518.pdf (AAAI-21, pp. 6723 ff.)
- First public: 2021 (AAAI-21, February 2021; exact online date not checked); version checked: AAAI proceedings PDF
- Access: full text
- Verified on: 2026-11-30
## Evidence by claim
- [C3.1] Abstract: "Our rationale is to select a mini-batch by minimizing the Maximum Mean Discrepancy (MMD) between the already selected mini-batches and the unselected training samples." - sequential (across-batch) discrepancy-minimising construction of the mini-batch ORDER: each new batch depends on all previously emitted batches.
- [C3.2] Abstract / Related work: "The proposed mini-batch sequencing strategy is deterministic and independent of the underlying network architecture and prediction task"; "the mini-batch sequence can be pre-computed independently for a given learning task" - the ordering is driven by an input-space kernel on the samples (Gaussian kernel, Sec. Experiments), not by gradients.
- [C3.1] Experiments: MNIST, CIFAR-10, SVHN with ResNet-18, SGD-momentum, "run for 35 epochs with a mini-batch size of 50" - multi-epoch small vision tasks; evaluation by test error/loss; no gradient-noise, variance or anti-correlation analysis; no language model; kernel-matrix + LP cost.
