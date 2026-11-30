import numpy as np, time, sys
sys.path.insert(0, '.')
from pilot import run_B
d, T = 64, 5000
t0 = time.time()
print("omega sigma r K | loss_last1000/full  mean_cos  frac_win_cos<0.8  mean_res")
for omega in [0, 1e-3]:
    for sigma in [0, 0.01]:
        full = run_B(d, d, 128, omega, sigma, 0.2, 0.9, T, 0)
        none = run_B(d, 0, 128, omega, sigma, 0.2, 0.9, T, 0)
        Lf = full['loss'][-1000:].mean()
        print(f"{omega:g} {sigma:g} full  L={Lf:.3e}  none L/full={none['loss'][-1000:].mean()/Lf:.3f} cos={none['cos'][500:].mean():.3f}")
        for r in [4, 8, 16, 32]:
            o = run_B(d, r, 128, omega, sigma, 0.2, 0.9, T, 0)
            c = o['cos'][500:]; nw = len(c)//128
            wc = c[:nw*128].reshape(nw,128).mean(1)
            print(f"{omega:g} {sigma:g} r={r:3d} K=128 | {o['loss'][-1000:].mean()/Lf:7.3f}  {c.mean():.3f}  {np.mean(wc<0.8):.2f}  {o['res'][500:].mean():.3f}")
print("time", time.time()-t0)
