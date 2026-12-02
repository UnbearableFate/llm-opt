# Globally Optimal Parameters for On-Line Learning in Multilayer Neural Networks
- Authors: David Saad, Magnus Rattray
- Link: https://publications.aston.ac.uk/id/eprint/38397/1/NCRG_97_013.pdf
- First public: 1997 (Aston University technical report NCRG/97/013; journal version cited as Phys. Rev. Lett. 79 (13), 2578 (1997) in the reference list of arXiv:2507.07907; journal page itself not opened); version checked: Aston repository PDF
- Access: full text (PDF text extraction; old font encoding, numbers partly lost)
- Verified on: 2026-11-30
## Evidence by claim
- [C8.2] Results, first example (soft committee machine, K=M, noiseless): in the symmetric phase "the learning rate grows quickly until stabilizing at an almost fixed value ... the maximal learning rate for which the vectors do not show an uncontrollable growth, thus resulting in the shortest symmetric phase" - a variationally optimal time-dependent learning rate through the permutation-symmetric plateau; the optimum RAISES the rate on the plateau rather than slowing down, and it is computed from the order-parameter equations, not from early-warning statistics.
- [C8.2] Same section: "As the system escapes the symmetric phase, we see an increase in the learning rate towards another fixed value."
- [C8.3] Second example (output noise): "As the symmetry breaks one should therefore gradually modify the decay rate from a constant until it is proportional to 1/alpha" - the optimal decay shape after symmetry breaking tends to 1/alpha; finite time windows produce a 'greedy' drop of the learning rate at the end of the window.
