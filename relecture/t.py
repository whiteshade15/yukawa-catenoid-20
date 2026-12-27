import sys;sys.path.insert(0,'.')
from r import *
n,h,X=load(O+'360_0.8.xyz');X=X.astype(float);d=np.sqrt(((X[:,None]-X[None])**2).sum(-1))+9*np.eye(n)
e=np.exp(-10*d)/d;np.fill_diagonal(e,0);s=e.sum(1)
i=np.argsort(s)[:4];print('weakest',[(int(j),s[j],X[j,2],np.sort(d[j])[:7].round(3)) for j in i]);print('median',np.median(s))
