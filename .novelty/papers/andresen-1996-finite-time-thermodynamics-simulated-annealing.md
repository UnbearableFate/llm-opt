# Finite-Time Thermodynamics and Simulated Annealing (with: Y. Nourani and B. Andresen, A comparison of simulated annealing cooling strategies, J. Phys. A 31 (1998) 8373)
- Authors: Bjarne Andresen (1996 chapter); Yaghout Nourani, Bjarne Andresen (1998 article)
- Link: https://www.fys.ku.dk/~andresen/BAhome/ownpapers/Shiner_book_FTT-SA.pdf ; https://www.fys.ku.dk/~andresen/BAhome/ownpapers/perm-annealSched.pdf
- First public: 1996 (in J. S. Shiner (ed.), Entropy and Entropy Generation, Kluwer, pp. 111-127); 1998 (J. Phys. A: Math. Gen. 31, 8373-8385); versions checked: author-hosted PDFs
- Access: full text (PDF text extraction), read selectively
- Verified on: 2026-11-30
## Evidence by claim
- [C8.2] Andresen 1996, Sec. 4: "the surrounding temperature must be decreased slowly due to phase transitions or regions of large heat capacity or slow internal relaxation" and adaptive schedules "which take such variations into account are preferable" - control of the cooling rate from measured fluctuations (heat capacity = energy variance) and relaxation time, i.e. slow down where critical slowing down shows; for simulated annealing, not SGD.
- [C8.3] Andresen 1996, Eq. (2.14) and Nourani & Andresen 1998, Eq. (6): constant-thermodynamic-speed schedule dT/dt = -v T / (eps sqrt(C)), "where C is the heat capacity, and eps is the relaxation time of the system, both of which may depend on T" (attributed to Salamon, Nulton et al. 1988) - a non-linear cooling shape prescribed by the relaxation time; eps is estimated from the second-largest eigenvalue of the transition matrix.
- [C8.3] Nourani & Andresen 1998, abstract: among constant thermodynamic speed, exponential, logarithmic and linear cooling for a fixed number of iterations, "The constant thermodynamic speed schedule is shown to be the best".
