import sys;sys.path.insert(0,'.')
from r import *
for k in ["360_0.8","550_0.8","340_0.525"]:
  for P in(O,R):
    n,h,X=load(P+k+'.xyz');c=float(k.split('_')[1]);zm=float(L(c)*np.arccosh(1/L(k.split('_')[1])))
    q,E,g,l,na=pol(X,c,zm);E,G,H=fg(q,c,True);f=free(q,G,zm);sc=np.r_[c*np.cosh(q[n:]/c),np.cosh(q[n:]/c)]
    idx=np.where(f)[0];lam,U=eigh(H[np.ix_(f,f)]/np.outer(sc[f],sc[f]))
    print(k,P[-5:],'min multiplier',abs(G[n:][~f[n:]]).min(),'lam',lam[:5])
    rot=np.zeros(2*n);rot[:n]=sc[:n];rot=rot[f];rot/=np.linalg.norm(rot);print('  |H rot|',np.linalg.norm(H[np.ix_(f,f)]/np.outer(sc[f],sc[f])@rot),'overlap',abs(U[:,:4].T@rot))
    # mode orthogonal to rot
    V=U[:,:2]@np.array([-(U[:,1]@rot),U[:,0]@rot]);V/=np.linalg.norm(V);full=np.zeros(2*n);full[idx]=V
    w=full[:n]**2+full[n:]**2;o=np.argsort(-w)[:6];print('  soft mode participation',1/(w**2).sum(),'top',[(int(i),round(float(w[i]),3),round(float(q[n+i]/zm),4)) for i in o])
    for t in(1e-3,3e-3,1e-2,3e-2,1e-1):
        r=[]
        for s in(t,-t):
            q2=q+s*full/sc;q2[n:]=np.clip(q2[n:],-zm,zm);d=fg(q2,c)[0]-E
            q3=q2
            r.append("%.3e"%d)
        print('   t',t,r)
