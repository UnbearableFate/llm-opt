"""H07-P1 gate-1 engine (H-0039, research/work/T-0041/plan.md section 2).

Does projecting AdamW's de-decayed displacement onto a causal rank-8/16 basis keep >= 90 % of the
dev-loss improvement of full updates over 128 real steps, at R1's three forks?

Modules
    layout      flat parameter order, ``d_n = theta_{n+1} - (1 - eta_n wd_g) theta_n`` (``DisplacementTap``)
    linalg      FP64-accumulated basis products
    sketch      weighted thin-SVD sketch (``WeightedSketch``), exact window reference, principal angles
    replay      early checkpoint -> basis window -> 256-step window -> fork (bases, series, integrity)
    arms        ``full`` / ``proj{r}`` / ``comp{r}`` / ``fresh{r}`` as fork-grid arms
    evaluation  per-sequence dev NLL (``Runner.evaluate``'s forward, one sum per sequence)
    analysis    plan section 2: bootstrap, identifiability, retention, gate 1
    pipeline    one fork end to end; ``python -m physopt.experiments.h07_p1`` is the command line
"""
