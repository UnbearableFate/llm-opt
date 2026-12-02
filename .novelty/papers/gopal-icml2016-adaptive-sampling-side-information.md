# Adaptive Sampling for SGD by Exploiting Side Information
- Authors: Siddharth Gopal
- Link: https://proceedings.mlr.press/v48/gopal16.html (ICML 2016, PMLR 48:364-372)
- First public: 2016 (ICML 2016; exact date not recorded); version checked: PMLR abstract page
- Access: abstract only
- Verified on: 2026-11-30
## Evidence by claim
- [C3.2] Abstract (paraphrase): instead of a distribution over individual instances, the method keeps a distribution over classes defined by side information attached to each instance (class labels given as the example), "adaptively estimated" during optimisation to give the largest reduction in gradient variance; faster convergence reported on highly multiclass datasets - cheap side information defines the bins whose sampling rates are tuned for gradient-variance reduction (importance-type sampling over bins, each step drawn independently).
