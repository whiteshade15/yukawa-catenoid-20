import sys,re,numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize,brentq
from scipy.linalg import eigh,lstsq
O='../configurations/';R='ref/'
L=np.longdouble
def load(p):
    t=open(p).read().split('\n');n=int(t[0]);X=[list(map(L,l.split()[1:4])) for l in t[2:] if l.strip()]
    return n,t[1],np.array(X,dtype=L)
def Epp(X):
    d=X[:,None]-X[None];r=np.sqrt((d*d).sum(-1));np.fill_diagonal(r,1)
    v=np.exp(-10*r)/r;np.fill_diagonal(v,0);np.fill_diagonal(r,9);return v.sum(1)/2,r.min()
def emb(q,c):
    n=len(q)//2;a,z=q[:n],q[n:];C=c*np.cosh(z/c);return np.stack([C*np.cos(a),C*np.sin(a),z],1)
def fg(q,c,hess=False):
    n=len(q)//2;a,z=q[:n],q[n:];ch,sh=np.cosh(z/c),np.sinh(z/c);ca,sa=np.cos(a),np.sin(a)
    X=np.stack([c*ch*ca,c*ch*sa,z],1);d=X[:,None]-X[None];r2=(d*d).sum(-1);np.fill_diagonal(r2,1);r=np.sqrt(r2)
    v=np.exp(-10*r)/r;np.fill_diagonal(v,0)
    p=-v*(10+1/r)                      # V'
    w=p/r;G=w.sum(1)[:,None]*X-w@X
    Ja=np.stack([-c*ch*sa,c*ch*ca,0*z],1);Jz=np.stack([sh*ca,sh*sa,1+0*z],1)
    g=np.r_[(G*Ja).sum(1),(G*Jz).sum(1)];E=v.sum()/2
    if not hess:return E,g
    pp=v*(100+20/r+2/r2)               # V''
    A=(pp-w)/r2
    K=A[...,None,None]*d[...,:,None]*d[...,None,:]+w[...,None,None]*np.eye(3)
    D=K.sum(1);J=np.stack([Ja,Jz],0)
    H=np.zeros((2*n,2*n))
    for s in range(2):
        for t in range(2):
            B=-np.einsum('ik,ijkl,jl->ij',J[s],K,J[t]);B[range(n),range(n)]=np.einsum('ik,ikl,il->i',J[s],D,J[t]);H[s*n:s*n+n,t*n:t*n+n]=B
    aa=np.stack([-c*ch*ca,-c*ch*sa,0*z],1);az=np.stack([-sh*sa,sh*ca,0*z],1);zz=np.stack([ch*ca/c,ch*sa/c,0*z],1)
    i=np.arange(n);H[i,i]+=(G*aa).sum(1);H[n+i,n+i]+=(G*zz).sum(1);x=(G*az).sum(1);H[i,n+i]+=x;H[n+i,i]+=x
    return E,g,H
def free(q,g,zm):
    n=len(q)//2;z=q[n:];gz=g[n:]
    act=((z>=zm-1e-9)&(gz<=0))|((z<=-zm+1e-9)&(gz>=0));return np.r_[np.ones(n,bool),~act]
def pol(X,c,zm):
    X=X.astype(float);n=len(X);q=np.r_[np.arctan2(X[:,1],X[:,0]),np.clip(X[:,2],-zm,zm)];b=[(None,None)]*n+[(-zm,zm)]*n
    for _ in range(4):
        q=minimize(fg,q,args=(c,),jac=True,method='L-BFGS-B',bounds=b,options=dict(maxiter=20000,maxfun=40000,maxcor=30,ftol=0,gtol=1e-10)).x
    for _ in range(6):
        E,g,H=fg(q,c,True);f=free(q,g,zm)
        if abs(g[f]).max()<1e-12:break
        lam,U=eigh(H[np.ix_(f,f)]);
        if (lam< -1e-7).any():break
        k=lam>1e-8;s=np.zeros(2*n);s[f]=-U[:,k]@((U[:,k].T@g[f])/lam[k])
        if abs(s).max()>.02:break
        q2=q+s;q2[n:]=np.clip(q2[n:],-zm,zm)
        if fg(q2,c)[0]>E+1e-10:break
        q=q2
    E,g,H=fg(q,c,True);f=free(q,g,zm)
    sc=np.r_[c*np.cosh(q[n:]/c),np.cosh(q[n:]/c)];sf=sc[f];lam=eigh(H[np.ix_(f,f)]/np.outer(sf,sf),eigvals_only=True)
    return q,E,abs(g[f]).max(),lam[:3],(~f).sum()
def one(k):
    n,c=k.split('_');n=int(n);cl=L(c);c=float(c)
    zm=cl*np.arccosh(1/cl);out=dict(k=k)
    S=[]
    for nm,p in(('ref',R),('our',O)):
        m,h,X=load(p+k+'.xyz');e,dm=Epp(X)
        rad=np.sqrt(X[:,0]**2+X[:,1]**2)
        q0=np.r_[np.arctan2(X[:,1],X[:,0]),X[:,2]].astype(float)
        E0,g0,H0=fg(np.r_[q0[:n],np.clip(q0[n:],-float(zm),float(zm))],c,True);f=free(q0,g0,float(zm))
        q,E,gm,lam,na=pol(X,c,float(zm));XP=emb(q.astype(L),cl);ep,_=Epp(XP)
        out[nm]=dict(n=(m,len(X)),E=e.sum(),surf=abs(rad-cl*np.cosh(X[:,2]/cl)).max(),over=(abs(X[:,2])-zm).max(),dm=dm,g=abs(g0[f]).max(),EP=ep.sum(),gP=gm,lam=lam,nact=na,move=np.sqrt(((XP-emb(np.r_[np.arctan2(X[:,1],X[:,0]),X[:,2]],cl))**2).sum(1)).max(),head=h)
        S.append(np.sort(ep.astype(float)))
    out['dsort']=abs(S[0]-S[1]).max();out['nd']=(abs(S[0]-S[1])>1e-6).sum()
    return out
if __name__=='__main__':
    # derivative self test
    rng=np.random.default_rng(1);c=.6;q=np.r_[rng.uniform(0,6,12),rng.uniform(-.5,.5,12)];E,g,H=fg(q,c,True);h=1e-6;I=np.eye(24)
    print('selftest',max(abs((fg(q+h*v,c)[0]-fg(q-h*v,c)[0])/2/h-g[i]) for i,v in enumerate(I)),max(abs((fg(q+h*v,c)[1]-fg(q-h*v,c)[1])/2/h-H[i]).max() for i,v in enumerate(I)))
    t=open('table.html').read();T={}
    for blk in re.split(r'<TR>',t):
        d=re.findall(r'<TD ALIGN="CENTER">([\d.]+)</TD>',blk)
        if len(d)==3:T[d[0]+'_'+str(float(d[1]))]=d[2]
    print('table entries',len(T))
    import os;ks=sorted(f[:-4] for f in os.listdir(O))
    for o in Pool(4).imap(one,ks):
        r,u=o['ref'],o['our'];tb=T.get(o['k'])
        print(f"\n{o['k']} table={tb} Eref-table={float(r['E']-L(tb)):.1e} gain={float(L(tb)-u['E']):.4e} gain_vs_polishedref={float(r['EP']-u['EP']):.4e} dsort={o['dsort']:.2e} nd={o['nd']}")
        for m,s in(('ref',r),('our',u)):print(' ',m,s['n'],'E=%.11f'%s['E'],'surf %.1e over %.1e dmin %.4f g %.1e | pol dE %.1e g %.1e move %.1e nact %d lam'%(s['surf'],s['over'],s['dm'],s['g'],s['EP']-s['E'],s['gP'],s['move'],s['nact']),s['lam'],flush=True)
