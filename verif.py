# Contrôle indépendant (mpmath 40 chiffres pour l'énergie, numpy pour le gradient) : python3 verif.py dossier cambridge.tsv
import sys,glob,re,mpmath as mp,numpy as np
mp.mp.dps=40
tab={(l.split()[0],float(l.split()[1])):l.split()[2] for l in open(sys.argv[2]) if l[0]!='#'}
def E(P):
    s=mp.mpf(0)
    for i in range(len(P)):
        for j in range(i):
            r=mp.sqrt(sum((a-b)**2 for a,b in zip(P[i],P[j]))); s+=mp.exp(-10*r)/r
    return s
print('N c publie nouveau ecart |grad|max dist_min')
for f in sorted(glob.glob(sys.argv[1]+'/*.xyz')):
    N,c=re.match(r'.*/(\d+)_([\d.]+)\.xyz',f).groups(); cm=mp.mpf(c); zm=cm*mp.acosh(1/cm)
    L=[l.split()[1:4] for l in open(f).read().splitlines()[2:]]; assert len(L)==int(N)
    P=[]
    for x,y,z in L:   # on reprojette exactement sur la surface : angle et z seulement
        x,y,z=map(mp.mpf,(x,y,z)); z=max(-zm,min(zm,z)); a=mp.atan2(y,x); w=cm*mp.cosh(z/cm)
        q=(w*mp.cos(a),w*mp.sin(a),z); assert max(abs(q[0]-x),abs(q[1]-y))<1e-9; P.append(q)
    e=E(P); A=np.array([[float(t) for t in p] for p in P]); D=A[:,None]-A[None]; r=np.sqrt((D**2).sum(2)); np.fill_diagonal(r,1e9)
    F=((np.exp(-10*r)/r*(10+1/r)/r)[:,:,None]*D).sum(1)  # force
    cc=float(c); ph=np.arctan2(A[:,1],A[:,0]); tu=np.c_[-np.sin(ph),np.cos(ph),0*ph]; sh=np.sinh(A[:,2]/cc); tv=np.c_[sh*np.cos(ph),sh*np.sin(ph),1+0*ph]/np.cosh(A[:,2]/cc)[:,None]
    fu=(F*tu).sum(1); fv=(F*tv).sum(1); b=abs(abs(A[:,2])-float(zm))<1e-9; out=b&(fv*np.sign(A[:,2])>0); fv=np.where(out,0,fv)
    ref=mp.mpf(tab[(N,cc)]); print(N,c,tab[(N,cc)],mp.nstr(e,15),mp.nstr(ref-e,8),'%.1e'%max(abs(fu).max(),abs(fv).max()),'%.4f'%r.min(),flush=True)
