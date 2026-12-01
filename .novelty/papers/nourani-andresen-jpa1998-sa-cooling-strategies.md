# A comparison of simulated annealing cooling strategies
- Authors: Yaghout Nourani, Bjarne Andresen
- Link: https://www.fys.ku.dk/~andresen/BAhome/ownpapers/perm-annealSched.pdf (J. Phys. A: Math. Gen. 31 (1998) 8373-8385, per PDF header)
- First public: 1998 (received 1997-08-04, final form 1998-07-14, per PDF header); version checked: author-hosted PDF
- Access: full text (PDF text extracted with mutool)
- Verified on: 2026-11-30
## Evidence by claim
- [C9.2] Sec. 3, Eq. (6): "The schedule leading to least overall dissipation (entropy production) is dT/dt = -v_s T/(eps sqrt(C)) where C is the heat capacity, and eps is the relaxation time of the system" - Constant-thermodynamic-speed cooling: the rate is set adaptively from energy fluctuations (heat capacity) and relaxation time; Eq. (7) is the far-from-equilibrium correction of Andresen & Gordon 1994 (ref. [5]); origin cited as Salamon et al. 1988 (ref. [2]) and Salamon & Berry 1983 (ref. [3]); those three were not opened here.
- [C9.1] Abstract / Sec. 5: test systems are "a simple three-state system and an NP-complete system of permanents"; no neural-network training, SGD or learning-rate schedule is involved.
