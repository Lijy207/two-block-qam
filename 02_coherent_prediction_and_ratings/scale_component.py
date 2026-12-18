"""Scale-dependent block updates and the training-only residual neighborhood."""
import numpy as np
from rank_component import Q, rounding

def two_block(tr,n,m,lam):
    i,j,r=tr.T;y=(r[:,None]>=np.arange(2,6)).astype(float)
    means=np.rint(y.mean(0)*Q).astype('i8')
    y=y-means/Q
    def aggregate(ids,v,n):
        return np.column_stack([np.bincount(ids,weights=v[:,k],minlength=n) for k in range(4)])
    B0=np.zeros((m,4),dtype='i8')
    B1=np.rint(Q*aggregate(j,y,m)/(np.bincount(j,minlength=m)[:,None]+5)).astype('i8')
    def update(ids,n,offset,scale):
        X=scale/Q
        t=y-offset/Q
        aa=np.bincount(ids,minlength=n)[:,None]+5
        bb=aggregate(ids,X*X,n)+lam
        ab=aggregate(ids,X,n)
        ay=aggregate(ids,t,n); by=aggregate(ids,t*X,n)
        det=aa*bb-ab*ab
        b=np.rint(Q*(ay*bb-by*ab)/det).astype('i8')
        s=np.rint(Q*(by*aa-ay*ab)/det).astype('i8')
        return b,s
    for _ in range(12):
        A0,A1=update(i,n,B0[j],B1[j])
        B0,B1=update(j,m,A0[i],A1[i])
    return means,A0,A1,B0,B1

def ordinal(data,pars):
    u,i=data[:,:2].T
    mu,a,p,b,q=pars
    prob=mu+a[u]+b[i]+rounding(p[u]*q[i],Q)
    return np.clip(prob,0,Q).sum(1)+Q

def neighbors(tr,n,m,bias):
    u,v,r=tr.T
    mu,a,b=bias
    residual=np.zeros((n,m))
    residual[u,v]=r-(mu+a[u]+b[v])/Q
    obs=np.zeros((n,m)); obs[u,v]=1
    def side(R,O):
        den=(R*R)@O.T
        overlap=O@O.T
        weight=(R@R.T)/np.sqrt(np.maximum(den*den.T,1e-30))*overlap/(overlap+20)
        np.fill_diagonal(weight,0)
        inds=np.argpartition(weight,-40,axis=1)[:,-40:]
        val=np.clip(np.take_along_axis(weight,inds,axis=1),0,1)
        # Store quantized weights for a deterministic integer readout.
        return inds,np.rint(val*Q).astype('i8')
    iu,wu=side(residual,obs)
    ii,wi=side(residual.T,obs.T)
    return dict(iu=iu,wu=wu,ii=ii,wi=wi,R=np.rint(residual*Q).astype('i8'),O=obs.astype('i1'))

def contribution(data,nb):
    u,v=data[:,:2].T
    iu,wu,ii,wi,R,O=[nb[k] for k in ("iu","wu","ii","wi","R","O")]
    num=(R[iu[u],v[:,None]]*wu[u]).sum(1)+(R[u[:,None],ii[v]]*wi[v]).sum(1)
    den=Q+(O[iu[u],v[:,None]]*wu[u]).sum(1)+(O[u[:,None],ii[v]]*wi[v]).sum(1)
    return rounding(num,den)

def combine(y0,y1,delta,group,low,high,knn):
    w=np.where(group,high,low)
    return np.clip(y0+rounding(w*(y1-y0)+knn*delta,4),Q,5*Q)
