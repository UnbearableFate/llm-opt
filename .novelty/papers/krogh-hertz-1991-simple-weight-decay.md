# A Simple Weight Decay Can Improve Generalization
- Authors: Anders Krogh, John A. Hertz
- Link: https://papers.nips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html
- First public: 1991 (Advances in Neural Information Processing Systems 4, pp. 950-957; published 1992); version checked: proceedings PDF (OCR text)
- Access: full text (PDF OCR text extraction)
- Verified on: 2026-11-30
## Evidence by claim
- [C7.1] Sec. 3 (linear network, eigenbasis of the input covariance A): "Outside the pattern subspace A_r = 0, and the corresponding part of v_r will be constant"; "When learning with a weight decay lambda > 0, the constant part in V_perp will decay to zero asymptotically (as e^(-lambda t))" - old-literature statement that in flat (zero-curvature) directions weight decay is the only restoring force and acts at rate lambda.
- [C7.1] Abstract / Sec. 4: weight decay "suppresses any irrelevant components of the weight vector" and "can suppress some of the effects of static noise on the targets" - noise here is static label noise, not optimizer update noise; no spectral (singular-value bulk) formulation and no learning-rate schedule.
