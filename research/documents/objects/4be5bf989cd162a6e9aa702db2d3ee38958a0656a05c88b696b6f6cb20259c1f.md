# T-0060 · K=16 constant-step screen

Neither toy produced an ordered-to-disordered bracket on the sealed grid. The committee was ordered at the three smallest step sizes, through η = 0.125. The mixture was ordered at the five smallest step sizes, through η = 1.25. All higher settings were unresolved after pooling both starts and both seeds. The screen leaves the existence and location of a transition inconclusive at these horizons.

## Grid labels

Each seed column lists the near-symmetric start first and the specialized start second. O denotes ordered and U denotes unresolved. Zero individual trajectories met the sealed disordered criterion.

| Arm | η | Seed 61301 | Seed 61302 | Pooled |
| --- | ---: | :---: | :---: | :---: |
| Committee | 0.025 | O / O | O / O | Ordered |
| Committee | 0.0625 | O / O | O / O | Ordered |
| Committee | 0.125 | O / O | O / O | Ordered |
| Committee | 0.25 | U / O | U / O | Unresolved |
| Committee | 0.5 | U / U | U / U | Unresolved |
| Committee | 1.0 | U / U | U / U | Unresolved |
| Committee | 2.0 | U / U | U / U | Unresolved |
| Mixture | 0.025 | O / O | O / O | Ordered |
| Mixture | 0.1 | O / O | O / O | Ordered |
| Mixture | 0.4 | O / O | O / O | Ordered |
| Mixture | 0.8 | O / O | O / O | Ordered |
| Mixture | 1.25 | O / O | O / O | Ordered |
| Mixture | 1.6 | U / U | U / U | Unresolved |
| Mixture | 1.85 | U / U | U / U | Unresolved |

## Behavior near the change in labels

- **Committee.** At η = 0.125, the near-symmetric run at seed 61302 barely cleared the 0.70 common-gain threshold (0.707 and 0.719), retained three defects per probe in both late windows, and had about twice the RMS row norm of its paired specialized run. At η = 0.25, both specialized starts remained ordered and both near-symmetric starts became unresolved. Across all committee runs at η ≥ 0.25, window identity retention ranged from 0.431 to 1.000, above the disorder cutoff of 0.125. At η = 2, window RMS row norms rose from 53.6–55.0 to 59.0–60.6 across the four trajectories. In the seed 61301 near-symmetric trajectory, 97.0% and 97.5% of held-out preactivations satisfied `|w·x| ≥ 2` in the two late windows. This descriptive saturation measure uses the stored normalized row responses multiplied by the row norms and the fixed evaluation inputs regenerated from the seed. The large-step runs exhibit substantial norm growth and tanh saturation.
- **Mixture.** At η = 1.25, mean common gain stayed at 0.906–0.912 and identity retention at 1 across all late windows, even with 16 defects at every late probe under the distance cutoff. At η = 1.6 and 1.85, every window met the identity-retention cutoff, but instantaneous gains were 0.772–0.789 and 0.560–0.594, respectively, above the disorder cutoff of 0.55. The large-step identity mixing coexisted with instantaneous alignment. The window mean held-out error rose from 2.58–2.70 at η = 1.25 to 19.67–23.75 at η = 1.85.

## Representative trajectories

Each sequence shows probes at 0%, 25%, 50%, 75%, and 100% of the horizon. The gain in the trajectory columns uses the optimal assignment at each probe. The last column uses the single common assignment fit on all 16 late probes.

| Arm | Seed | η | Start | Instantaneous gain | Defect count | RMS row norm | Common gain, early → late |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| Committee | 61302 | 0.125 | Near-symmetric | .004 / .697 / .708 / .710 / .723 | 16 / 4 / 3 / 3 / 3 | 1.00 / 1.77 / 2.07 / 2.29 / 2.40 | .707 → .719 |
| Committee | 61301 | 0.25 | Near-symmetric | .004 / .566 / .540 / .531 / .540 | 15 / 6 / 6 / 7 / 8 | 1.00 / 4.61 / 5.67 / 6.41 / 7.01 | .516 → .495 |
| Committee | 61301 | 0.25 | Specialized | .937 / .897 / .878 / .895 / .878 | 0 / 0 / 0 / 0 / 0 | 1.00 / 1.61 / 1.65 / 1.58 / 1.60 | .894 → .894 |
| Committee | 61301 | 2.0 | Near-symmetric | .004 / .430 / .416 / .403 / .415 | 15 / 9 / 9 / 10 / 11 | 1.00 / 42.30 / 50.87 / 56.84 / 61.74 | .401 → .411 |
| Mixture | 61301 | 1.25 | Near-symmetric | .441 / .912 / .920 / .901 / .895 | 16 / 16 / 16 / 16 / 16 | .010 / 3.01 / 3.01 / 3.00 / 3.05 | .906 → .910 |
| Mixture | 61301 | 1.6 | Near-symmetric | .441 / .772 / .783 / .789 / .771 | 16 / 16 / 16 / 16 / 16 | .010 / 3.42 / 3.48 / 3.76 / 3.41 | .135 → .084 |
| Mixture | 61301 | 1.85 | Near-symmetric | .441 / .643 / .542 / .533 / .629 | 16 / 16 / 16 / 16 / 16 | .010 / 5.99 / 6.26 / 6.18 / 6.40 | .098 → .139 |

## Execution and provenance

| Arm | Seed | Attempt | Result | Run wall seconds | Ordered / disordered / unresolved settings |
| --- | ---: | --- | --- | ---: | --- |
| Committee | 61301 | ATT-0409-1 | RES-0380 | 65.79 | 3 / 0 / 4 |
| Committee | 61302 | ATT-0410-1 | RES-0381 | 66.03 | 3 / 0 / 4 |
| Mixture | 61301 | ATT-0411-1 | RES-0382 | 7.79 | 5 / 0 / 2 |
| Mixture | 61302 | ATT-0412-1 | RES-0383 | 7.62 | 5 / 0 / 2 |

- E-0023@1 ran at the sealed commit `5f57509373f601e84aad021e0b964332c37c04b9` under DOC-0101@2 and the `synthetic-screen` split. The four sequential attempts took 151 seconds wall across the sequence and 146.46 CPU seconds in the run processes (U-0053). All four succeeded on the first attempt, with zero trials, GPU-hours, or training tokens.
- The local x86_64 AMD EPYC 9354P ran with all OMP, OpenBLAS, and MKL thread limits set to 1. The shared venv used Python 3.13.14, NumPy 2.5.5, SciPy 1.18.1, and PyYAML 6.0.4, matching the relevant versions in `uv.lock` blob `0c24bf4b58d2450bf34577ade601156858c67384`.
- The raw directory is `/home/yu/workspace/llm-opt-runs/T-0060-E-0023.N2hVAjLj`. The result manifests record the actual configurations, run times, and BLAKE2b digests of all 56 NPZs, four screen JSONs, and timing files and logs. The committed [pooled JSON](pooled.json) links all four manifests and records the outputs of the sealed pooling command and the two starts' labels at every seed and step size.
- Validation checked the full probe schedule and finite values for 1,848 observations, recomputed the late-window statistics and labels from the NPZs, and recomputed consensus and brackets. All four imported results matched the registration. RV-0077 passed on the sealed commit and verified the common-gain drift fix from RV-0076#F4. The attempt records retain the review flags from registration before RV-0077 answered.
