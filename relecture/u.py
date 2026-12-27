import sys;sys.path.insert(0,'.')
from r import *
k='360_0.8';n,h,X=load(O+k+'.xyz');c=.8;zm=float(L('0.8')*np.arccosh(1/L('0.8')))
q,E,g,l,na=pol(X,c,zm);_,G,H=fg(q,c,True);f=free(q,G,zm);sc=np.r_[c*np.cosh(q[n:]/c),np.cosh(q[n:]/c)]
lam,U=eigh(H[np.ix_(f,f)]/np.outer(sc[f],sc[f]));rot=np.r_[sc[:n],np.zeros(n)][f];rot/=np.linalg.norm(rot)
V=U[:,:2]@np.array([-(U[:,1]@rot),U[:,0]@rot]);full=np.zeros(2*n);full[f]=V;d=full/sc
z=q[n:]/zm;lay=np.round(z,3)
print('mean dangle by |z| band',[(b,int(((abs(z)>=a)&(abs(z)<b)).sum()),d[:n][(z>=a)&(z<b)].mean().round(4),d[:n][(z<=-a)&(z>-b)].mean().round(4)) for a,b in((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,.95),(.95,1.1))])
print('distinct z',len(np.unique(lay)),np.unique(lay,return_counts=True))
for t in(.03,.1,.3,1,2):
  for s in(t,-t):
    q2=q+s*d;q2[n:]=np.clip(q2[n:],-zm,zm)
    q3,E3,g3,l3,_=pol(emb(q2,c),c,zm);dd=(q3-q)[:n];dd=(dd+np.pi)%(2*np.pi)-np.pi
    print(s,'E3-E %.2e g %.1e'%(E3-E,g3),'angle spread after relax %.4f'%np.ptp(dd),l3,flush=True)
