import numpy as np, time
for d in [256, 512, 1024]:
    rng = np.random.default_rng(0)
    W = rng.standard_normal((d, d)); lam = rng.random(d)
    for rho in [0.25, 0.75]:
        r = int(d * rho); U = np.linalg.qr(rng.standard_normal((d, r)))[0]; M = np.zeros((r, d))
        t0 = time.time(); n = 20
        for _ in range(n):
            G = lam[:, None] * W            # O(d^2) stand-in for the gradient
            P = U.T @ G
            V = 0.1 * G + 0.9 * (U @ M)
            M = 0.1 * P + 0.9 * M
            W = W - 1e-3 * V
        print(f"B d={d} r={r}: {(time.time()-t0)/n*1e3:.1f} ms/step", flush=True)
    t0 = time.time(); n = 200
    for _ in range(n):
        G = lam[:, None] * W; W = W - 1e-3 * G
    print(f"base d={d}: {(time.time()-t0)/n*1e3:.2f} ms/step")
    for rr in [d // 16, d // 4]:
        t0 = time.time(); n = 20
        for _ in range(n):
            S, _ = np.linalg.qr(rng.standard_normal((d, rr))); Gt = S @ (S.T @ G)
        print(f"A d={d} r={rr}: {(time.time()-t0)/n*1e3:.1f} ms/observed step", flush=True)
