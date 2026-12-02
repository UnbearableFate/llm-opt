# A Direct Adaptive Method for Faster Backpropagation Learning: The RPROP Algorithm
- Authors: Martin Riedmiller, Heinrich Braun
- Link: https://doi.org/10.1109/ICNN.1993.298623 (IEEE International Conference on Neural Networks 1993, pp. 586-591)
- First public: 1993; version checked: conference paper PDF (course copy at cs.cmu.edu), text layer
- Access: full text
- Verified on: 2026-11-30
## Evidence by claim
- [C4.1][C4.2] Sec. II.A: "Every time the partial derivative of the corresponding weight w_ij changes its sign, which indicates that the last update was too big and the algorithm has jumped over a local minimum, the update-value Delta_ij is decreased by the factor eta^-." - A per-weight sign-change test on consecutive (batch) gradients reduces only that weight's step; coordinate-wise, not an eigen-direction, and no EMA.
- [C4.3] Sec. II.A: "If the derivative retains its sign, the update-value is slightly increased in order to accelerate convergence in shallow regions."
- [C4.1] Sec. I.B: names the Delta-Bar-Delta technique and the SuperSAB algorithm as earlier methods that adapt a weight-specific learning rate from the observed behaviour of the error function.
