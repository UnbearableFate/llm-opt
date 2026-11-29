# Analytic-only calibration 3b (delayed launch t_p+4): is the x-kick / y-kick memory transient material? (no fitted predictors)
# ||B C^-1/2||_2 = 1, dt 0.1; response r = x^pert - x^base; R5 = |rhat5 - r5| / |r5 - r0| at the launch.
import numpy as np, scipy.linalg as sla
def system(kappa,g,nx=8,ny=32,seed=0,spread=4.0):
    r=np.random.default_rng(seed); Q,_=np.linalg.qr(r.standard_normal((ny,ny)))
    lam=kappa*np.geomspace(1,spread,ny); C=(Q*lam)@Q.T
    B0=r.standard_normal((nx,ny)); B=g*B0/np.linalg.norm(B0@((Q/np.sqrt(lam))@Q.T),2)
    A=np.eye(nx)+B@np.linalg.solve(C,B.T); return np.block([[A,B],[B.T,C]]),B,C
dt=0.1; nx=8
def closures(M,B,C):
    P=sla.expm(-M*dt); Pxx,Pxy,Pyx,Pyy=P[:nx,:nx],P[:nx,nx:],P[nx:,:nx],P[nx:,nx:]
    G=np.linalg.solve(C,B.T); Om=Pxx-Pxy@G; Psi=Pyy+G@Pxy; Gam=Pyx+G@Pxx-Psi@G
    mori=(Om,[Pxy@np.linalg.matrix_power(Psi,l)@Gam for l in range(40)])
    plain=(Pxx,[Pxy@np.linalg.matrix_power(Pyy,l)@Pyx for l in range(40)])
    return P,mori,plain
def roll(cl,xs,t0,H,K=5):
    F,Ks=cl; xs=list(xs[:t0+1])
    for _ in range(K):
        n=len(xs)-1; xs.append(F@xs[n]+sum(Ks[l]@xs[n-1-l] for l in range(min(H,n))))
    return np.array(xs)
for sig in [0,0.01]:
  print('sigma',sig)
  for kappa in [1,10,100]:
    for g in [0.5,1.0]:
      M,B,C=system(kappa,g); ny=C.shape[0]; P,mori,plain=closures(M,B,C)
      r=np.random.default_rng(1); res={}
      for kind,lag in [('x',4),('y',4)]:
        for t in range(16):
          z=r.standard_normal(nx+ny); Z=[z]
          for _ in range(16): Z.append(P@Z[-1])
          zp=Z[-1].copy(); d=r.standard_normal(nx if kind=='x' else ny); d*=np.linalg.norm(zp[:nx])/np.linalg.norm(d)
          zk=zp.copy(); zk[:nx] += d if kind=='x' else 0; zk[nx:] += d if kind=='y' else 0
          Zb=list(Z); Zp=list(Z[:-1])+[zk]
          for _ in range(12): Zb.append(P@Zb[-1]); Zp.append(P@Zp[-1])
          Xb=np.array(Zb)[:,:nx]; Xp=np.array(Zp)[:,:nx]
          ob=lambda X: X+sig*np.linalg.norm(X,axis=1,keepdims=True)/np.sqrt(nx)*r.standard_normal(X.shape)
          Ob,Op=ob(Xb),ob(Xp); t0=16+lag; rr=Xp-Xb
          for name,cl,H in [('mori0',mori,0),('mori4',mori,4),('plain4',plain,4),('plainfull',plain,40)]:
            rh=roll(cl,Op,t0,H)[t0+5]-roll(cl,Ob,t0,H)[t0+5]
            res.setdefault((kind,name),[]).append(np.linalg.norm(rh-rr[t0+5])/np.linalg.norm(rr[t0+5]-rr[t0]))
      print(f' k{kappa:>3} g{g}: '+' '.join(f'{k}-{n} {np.median(v):.2e}' for (k,n),v in res.items()))
