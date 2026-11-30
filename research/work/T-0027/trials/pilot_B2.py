import numpy as np, time, sys
sys.path.insert(0, '.')
from pilot import run_B
d, T = 64, 5000
t0 = time.time()
# LR sensitivity: loss over last 1000 steps for full / none / r=16 at several eta
for omega, sigma in [(0, 0.01), (1e-3, 0), (1e-3, 0.01)]:
    print(f"omega={omega} sigma={sigma}")
    for eta in [0.05, 0.2, 0.5, 2.0, 5.0, 20.0]:
        row = []
        for r in [d, 16, 0]:
            o = run_B(d, r, 32, omega, sigma, eta, 0.9, T, 0)
            L = o['loss'][-1000:].mean()
            row.append(L)
        print(f"  eta={eta:5g} full={row[0]:.3e} r16K32={row[1]:.3e} none={row[2]:.3e}")
print("time", time.time()-t0)
