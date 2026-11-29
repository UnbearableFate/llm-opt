# Analytic calibration only (no fitted predictors): system timescales vs dt, Mori kernel decay, analytic-memory truncation error.
import numpy as np, scipy.linalg as sla, sys
def system(kappa,g,nx=8,ny=32,seed=0,spread=4.0):
    r=np.random.default_rng(seed)
    Q,_=np.linalg.qr(r.standard_normal((ny,ny)))
    lam=kappa*np.geomspace(1,spread,ny)
    C=(Q*lam)@Q.T
    Bh=r.standard_normal((nx,ny)); Bh/=np.linalg.norm(Bh,2)
    B=g*Bh
    A=np.eye(nx)+B@np.linalg.solve(C,B.T)
    M=np.block([[A,B],[B.T,C]])
    return M,A,B,C
def mori(M,B,C,dt,nx):
    P=sla.expm(-M*dt)
    Pxx,Pxy,Pyx,Pyy=P[:nx,:nx],P[:nx,nx:],P[nx:,:nx],P[nx:,nx:]
    G=np.linalg.solve(C,B.T)
    Om=Pxx-Pxy@G; Psi=Pyy+G@Pxy; Gam=Pyx+G@Pxx-Psi@G
    return P,Om,Psi,Gam,Pxy
def traj(P,z0,L):
    Z=[z0]
    for _ in range(L): Z.append(P@Z[-1])
    return np.array(Z)
for dt in [0.02,0.05,0.1]:
  print('dt',dt)
  for kappa in [1,10,100]:
    for g in [0.1,0.5,1.0]:
      M,A,B,C=system(kappa,g)
      ev=np.linalg.eigvalsh(M)
      P,Om,Psi,Gam,Pxy=mori(M,B,C,dt,8)
      rhoPsi=max(abs(np.linalg.eigvals(Psi)))
      # analytic truncated memory, 5-step free-roll error on random inits after burn-in 16, h=0,1,4 lags
      r=np.random.default_rng(1)
      errs={0:[],1:[],4:[],'full':[]}; disp=[]
      for t in range(20):
        z0=r.standard_normal(40); Z=traj(P,z0,40); X=Z[:,:8]
        t0=16
        for h in [0,1,4,'full']:
          H=t0 if h=='full' else h
          xs=list(X[:t0+1])
          for k in range(5):
            n=len(xs)-1
            nx_=Om@xs[n]+sum(Pxy@np.linalg.matrix_power(Psi,l)@Gam@xs[n-1-l] for l in range(min(H,n)))
            xs.append(nx_)
          errs[h].append(np.linalg.norm(xs[t0+5]-X[t0+5])/np.linalg.norm(X[t0+5]-X[t0]))
        disp.append(np.linalg.norm(X[t0+5]-X[t0])/np.linalg.norm(X[t0]))
      print(f' k{kappa:>3} g{g}: eigM [{ev[0]:.3f},{ev[7]:.3f}|{ev[8]:.2f},{ev[-1]:.1f}] rho(Psi)/step {rhoPsi:.3f} decay x over 40 steps {np.exp(-ev[0]*dt*40):.2e} disp5/|x| {np.median(disp):.3f} | analytic D5: h0 {np.median(errs[0]):.2e} h1 {np.median(errs[1]):.2e} h4 {np.median(errs[4]):.2e} full {np.median(errs["full"]):.2e}')
