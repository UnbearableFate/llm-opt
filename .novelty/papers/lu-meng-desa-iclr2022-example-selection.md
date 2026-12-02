# A General Analysis of Example-Selection for Stochastic Gradient Descent
- Authors: Yucheng Lu, Si Yi Meng, Christopher De Sa
- Link: https://openreview.net/forum?id=7gWSJrP3opB ; full text https://par.nsf.gov/servlets/purl/10412414 (ICLR 2022 camera-ready PDF); https://iclr.cc/virtual/2022/poster/7168 ; code https://github.com/EugeneLYC/qmc-ordering
- First public: ICLR 2022 (conference April 2022; OpenReview submission date not checked, no arXiv id found); version checked: ICLR 2022 camera-ready PDF
- Access: full text
- Verified on: 2026-11-30
## Evidence by claim
- [C3.1] Sec. 1: "the convergence rate of SGD depends on how fast the averages of consecutive example gradients ... converge to the full objective gradient" - the governing quantity is the error of averages over windows of CONSECUTIVE examples (a temporal discrepancy condition).
- [C3.1] Sec. 3, Assumption 2 / Eq. (2): sequence is "(gamma, C, Phi)-concentrating" if the squared error of the m-step average is <= (C^2 + Phi^2 ||grad f||^2)/m^gamma, gamma in [1,2] - gamma=1 is i.i.d. sampling, gamma=2 (cumulative error O(1) in m) is the low-discrepancy / without-replacement case.
- [C3.1] Sec. 3 (Synthetic experiments): "We run SGD in an online fashion - at iteration t we draw samples (x_t, y_t) from the underlying distribution ... against drawing using a QMC sequence (Sobol in [0,1]^d) via an inverse transform" ... "QMC ... achieves a O(1/t^2) rate compared to the O(1/t) rate of random sampling" - a single-pass (online, expected-risk) stream ordered by a low-discrepancy sequence; 10-dimensional synthetic least squares with known data distribution.
- [C3.1] Sec. 2: "our examples come from contiguous subsequences of a length-T QMC sequence that is used across all iterations" - low discrepancy is imposed ACROSS iterations, not within each mini-batch independently.
- [C3.1] Sec. 5: QMC-based data augmentation (Sobol-driven augmentation parameters, Prop. 6) and a greedy ordering that "sorts the examples before each epoch" using stale gradients - the practical algorithms are multi-epoch; experiments MNIST, CIFAR10/100, ImageNet; no language-model pretraining.
