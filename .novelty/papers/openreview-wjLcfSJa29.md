# Observation Does Not Imply Control: The Dynamics of Directional Curvature Interventions at the Edge of Stability
- Authors: anonymous (ICLR 2027 Conference Submission)
- Link: https://openreview.net/forum?id=wjLcfSJa29
- First public: 2026-09-18 (OpenReview creation date); version checked: abstract as returned by the OpenReview API, last modified 2026-11-15
- Access: abstract only (forum page and PDF returned a browser-verification page; no arXiv version found by title search)
- Verified on: 2026-11-30
## Evidence by claim
- [C4.2] Abstract: "rescaling the gradient along the top direction by 1/d does not lower late sharpness. It moves the linear-stability limit of the sign-flip oscillation from 2/eta to 2d/eta, and trajectories that enter that oscillation follow the moved limit upward." - Full-batch GD with the gradient component along the top Hessian direction divided by d; the direction comes from a curvature estimator (details not in the abstract).
- [C4.2][C4.3] Abstract: "Damping the sharp directions moves the stochastic level the wrong way, consistent with cap removal." - Mini-batch ResNet-18/CIFAR-100 with fixed-divisor and removal edits on the top eigenspace (k <= 20): late reference sharpness rises with actuation (+1.2, +3.6, +7.7 units), while a norm-matched random-direction edit gives +0.0.
- [C4.3] not in the abstract - no raised learning rate, no speed-up claim, and no Adam, Muon, Transformer or LLM experiment is mentioned.
- [C4.1] not in the abstract - keywords list Hessian eigenvalue / curvature; no iterate-based detector is mentioned.
