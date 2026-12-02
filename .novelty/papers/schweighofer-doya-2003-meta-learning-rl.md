# Meta-learning in Reinforcement Learning
- Authors: Nicolas Schweighofer, Kenji Doya
- Link: https://doi.org/10.1016/S0893-6080(02)00228-9
- First public: 2003-01 (Neural Networks 16(1):5-9); version checked: journal letter (CiteSeerX copy, doi 10.1.1.595.9882)
- Access: full text
- Verified on: 2026-11-30
## Evidence by claim
- [C2.1] Sec. 2: "sg(t) is a noise term with mean 0, drawn from a Gaussian distribution of mean 0, and variance v. A new value is drawn every n time steps, with n >> 1." - Each meta-parameter (discount γ, learning rate α, inverse temperature β) of the learner is perturbed by its own slowly varying random signal during one learning run.
- [C2.1] Sec. 2: "we compute the difference between a short-term and a long-term running average of the reward. Then, the correlation between this difference and the perturbation gives the meta-learning equation" - The meta-parameter mean is updated by correlating (demodulating) a reward signal with that parameter's own perturbation.
- [C2.1] Sec. 3.1: "we varied the number of meta-parameters that could be adjusted (i.e. γ alone, or γ and β, or finally γ, α, and β)." - Several learning hyperparameters including the learning rate are perturbed and adapted simultaneously; the learner is tabular Q-learning/Sarsa/actor-critic on an MDP (plus continuous TD pendulum swing-up for γ only), not a deep network, and perturbations are random, not sinusoidal.
- [C2.2] Sec. 2 and Sec. 4: update uses mid-term minus long-term reward averages with time constants τ1, τ2; "the time constants of the reward averaging are of the same order of magnitude, and are obviously related to the duration of the perturbation." - Time-scale choice of perturbation and averaging is discussed; no frequency/phase analysis separating short- from long-horizon effects.
