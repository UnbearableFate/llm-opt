# Analytic-only calibration v2: B normalized so ||B C^{-1/2}||_2 = 1 (static hidden effect g^2 independent of kappa).
import numpy as np, scipy.linalg as sla
def system(kappa,g,nx=8,ny=32,seed=0,spread=4.0):
    r=np.random.default_rng(seed)
    Q,_=np.linalg.qr(r.standard_normal((ny,ny)))
    lam=kappa*np.geomspace(1,spread,ny); C=(Q*lam)@Q.T
    B0=r.standard_normal((nx,ny)); Cmh=(Q/np.sqrt(lam))@Q.T
    B=g*B0/np.linalg.norm(B0@Cmh,2)
    A=np.eye(nx)+B@np.linalg.solve(C,B.T)
    return np.block([[A,B],[B.T,C]]),B,C
def mori(M,B,C,dt,nx):
    P=sla.expm(-M*dt); Pxx,Pxy,Pyx,Pyy=P[:nx,:nx],P[:nx,nx:],P[nx:,:nx],P[nx:,nx:]
    G=np.linalg.solve(C,B.T); Om=Pxx-Pxy@G; Psi=Pyy+G@Pxy; Gam=Pyx+G@Pxx-Psi@G
    return P,Om,Psi,Gam,Pxy
dt=0.1; L=36
for sig in [0,0.01,0.1]:
  print('sigma',sig)
  for kappa in [1,10,100]:
    for g in [0.1,0.5,1.0]:
      M,B,C=system(kappa,g); ny=C.shape[0]
      P,Om,Psi,Gam,Pxy=mori(M,B,C,dt,8)
      Ks=[Pxy@np.linalg.matrix_power(Psi,l)@Gam for l in range(L)]
      r=np.random.default_rng(1); out={h:[] for h in [0,1,4,8,'full']}
      for t in range(16):
        Z=[r.standard_normal(8+ny)]
        for _ in range(L): Z.append(P@Z[-1])
        X=np.array(Z)[:,:8]; Xo=X+sig*np.linalg.norm(X,axis=1,keepdims=True)/np.sqrt(8)*r.standard_normal(X.shape)
        for t0 in [16,24]:
          for h in out:
            H=t0 if h=='full' else h
            xs=list(Xo[:t0+1])
            for k in range(5):
              n=len(xs)-1; xs.append(Om@xs[n]+sum(Ks[l]@xs[n-1-l] for l in range(min(H,n))))
            out[h].append(np.linalg.norm(xs[t0+5]-X[t0+5])/np.linalg.norm(X[t0+5]-X[t0]))
      ev=np.linalg.eigvalsh(M)
      print(f' k{kappa:>3} g{g}: eigM[{ev[0]:.2f},{ev[7]:.2f}|{ev[8]:.2f}] rhoPsi {max(abs(np.linalg.eigvals(Psi))):.3f} |K0|/|Om| {np.linalg.norm(Ks[0],2)/np.linalg.norm(Om,2):.3f} | ana D5 med: '+' '.join(f'h{h} {np.median(v):.1e}' for h,v in out.items()))
