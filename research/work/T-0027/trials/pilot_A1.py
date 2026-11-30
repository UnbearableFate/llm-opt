import numpy as np, time, sys
sys.path.insert(0, '.')
from pilot import run_A
d, T = 64, 3000
t0 = time.time()
for omega, sigma in [(0, 0.01), (1e-3, 0.01)]:
    ref = run_A(d, d, 1.0, omega, sigma, 0.2, 0.9, T, 0)[-500:].mean()
    print(f"omega={omega} sigma={sigma} full-grad ref L={ref:.3e}")
    for r in [4, 16, 64]:
        row = []
        for p in [0.01, 0.02, 0.04, 0.08, 0.16, 0.5, 1.0]:
            L = run_A(d, r, p, omega, sigma, 0.2, 0.9, T, 0)
            row.append(L[-500:].mean() / ref)
        print(f"  r={r:3d} q=pr/d: " + "  ".join(f"p={p}:{x:.2g}" for p, x in zip([0.01,0.02,0.04,0.08,0.16,0.5,1.0], row)))
print("time", time.time()-t0)
