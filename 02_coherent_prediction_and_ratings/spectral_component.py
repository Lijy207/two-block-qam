"""Ordinal spectral-feature alternation and the first readout."""
import numpy as np
from rank_component import Q, rounding

def spectral(tr,n,m):
    d,e=np.bincount(tr[:,0],minlength=n),np.bincount(tr[:,1],minlength=m)
    a=np.zeros((n,m))
    a[tr[:,0],tr[:,1]]=1/np.sqrt((d[tr[:,0]]+10.)*(e[tr[:,1]]+10.))
    rng=np.random.default_rng(909)
    basis=np.linalg.qr(a@rng.standard_normal((m,28)),mode='reduced')[0]
    for _ in range(2):
        basis=np.linalg.qr(a@np.linalg.qr(a.T@basis,mode='reduced')[0],mode='reduced')[0]
    left,_,right=np.linalg.svd(basis.T@a,full_matrices=False)
    # Leading coordinates contain the common popularity component; the intercept is explicit.
    user=np.clip(np.sqrt(n)*(basis@left)[:,1:13],-3,3)
    item=np.clip(np.sqrt(m)*right.T[:,1:13],-3,3)
    return [np.rint(np.column_stack((np.ones(len(b)),b))*Q).astype("i8") for b in (user,item)],d,e

def ridge_constant(i,design,n,lam):
    dim=design.shape[1]
    mat=np.zeros((n,dim,dim))
    for a in range(dim):
        for b in range(a+1):
            mat[:,a,b]=mat[:,b,a]=np.bincount(i,weights=design[:,a]*design[:,b],minlength=n)
        mat[:,a,a]+=5 if a==0 else lam
    return np.linalg.inv(mat)

def train(tr,ux,ix,n,m,lam):
    i,j,r=tr.T
    y=(r[:,None]>=np.arange(2,6)).astype(float)
    means=np.rint(y.mean(axis=0)*Q).astype("i8")
    y=y-means/Q
    X=ix[j]/Q;Z=ux[i]/Q
    Ainv=ridge_constant(i,X,n,lam)
    Binv=ridge_constant(j,Z,m,lam)
    B=np.zeros((m,Z.shape[1],4),dtype="i8")
    def half(ids,x,inv,res):
        n,d=inv.shape[:2]
        rhs=np.empty((n,d,4))
        for k in range(d):
            for t in range(4):
                rhs[:,k,t]=np.bincount(ids,weights=x[:,k]*res[:,t],minlength=n)
        return np.rint((inv@rhs)*Q).astype("i8")
    for _ in range(12):
        A=half(i,X,Ainv,y-np.einsum("ik,ikt->it",Z,B[j])/Q)
        B=half(j,Z,Binv,y-np.einsum("ik,ikt->it",X,A[i])/Q)
    return means,A,B

def ordinal(data,ux,ix,par):
    u,v=data[:,:2].T
    means,A,B=par
    num=means*(Q)+np.einsum("ik,ikt->it",ux[u],B[v])+np.einsum("ik,ikt->it",ix[v],A[u])
    prob=np.clip(rounding(num,Q),0,Q)
    return Q+prob.sum(1),Q*(1+(prob>=Q//2).sum(1))

def readout(base,parts,group,med,w0,w1):
    mean,median=parts
    estimate=mean+rounding((median-mean)*med,4)
    coef=np.where(group,w1,w0)
    return np.clip(base+rounding((estimate-base)*coef,4),Q,5*Q)
