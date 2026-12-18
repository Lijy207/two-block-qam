"""Q16 bias and rank-four block updates for the final rating estimator."""
import hashlib
import numpy as np

Q = 65536

def digest(a):return hashlib.sha256(np.ascontiguousarray(a,dtype="<i8").tobytes()).hexdigest()

def rounding(n,d):
    a=n//d;rem=n-a*d
    return a+((2*rem>d)|((2*rem==d)&(a%2==1)))

def integer_sums(i,v,n):
    # Binary64 sums of integer summands are exact when the sum of absolute values is below 2^53.
    bound=int(abs(v).max())*int(np.bincount(i,minlength=n).max())
    if bound < 2**53:
        return np.bincount(i,weights=v,minlength=n).astype(np.int64)
    if bound >= 2**63:raise OverflowError("Accumulator capacity")
    out=np.zeros(n,dtype="i8");np.add.at(out,i,v);return out

def reference_bias(i,j,r,other,n,lam,mu,Q):
    # Independent path aggregates via sort and segmented reduction, separate rounding implementation.
    order=np.argsort(i,kind="stable");x=i[order]
    a=np.flatnonzero(np.r_[True,x[1:]!=x[:-1]])
    out=np.zeros(n,dtype="i8")
    top=np.add.reduceat(r[order]*Q-mu-other[j[order]],a)
    den=np.diff(np.r_[a,len(i)])+lam
    quot=np.abs(top)//den;left=np.abs(top)%den
    out[x[a]]=np.sign(top)*(quot+((left>den-left)|((left==den-left)&(quot%2!=0))))
    return out

def ibias(f,n,m,l,Q,check):
    i,j,r=f.T;mu=int(rounding(int(r.sum())*Q,len(r)))
    a=np.zeros(n,dtype="i8");b=np.zeros(m,dtype="i8");trace=[]
    for _ in range(30):
        a=rounding(integer_sums(i,r*Q-mu-b[j],n),np.bincount(i,minlength=n)+l)
        if check:assert np.array_equal(a,reference_bias(i,j,r,b,n,l,mu,Q))
        trace.append(digest(a))
        b=rounding(integer_sums(j,r*Q-mu-a[i],m),np.bincount(j,minlength=m)+l)
        if check:assert np.array_equal(b,reference_bias(j,i,r,a,m,l,mu,Q))
        trace.append(digest(b))
    return (mu,a,b),trace

def bareiss(g,h,Q):
    # Fraction-free elimination on the exact integer matrices. SPD implies positive leading minors.
    t=np.concatenate((g,h[:,:,None]*Q),axis=2).astype(object)
    prev=1
    for k in range(3):
        piv=t[:,k,k]
        nums=t[:,k+1:,k+1:]*piv[:,None,None]-t[:,k+1:,k,None]*t[:,None,k,k+1:]
        if k:nums=nums//prev[:,None,None]
        t[:,k+1:,k+1:]=nums
        prev=piv
    den=t[:,3,3]
    out=np.zeros((len(g),4),dtype=object)
    for k in range(3,-1,-1):
        v=t[:,k,4]*den-(t[:,k,k+1:4]*out[:,k+1:4]).sum(1)
        out[:,k]=v//t[:,k,k]
    return np.asarray(rounding(out,den[:,None]),dtype=np.int64)

def iridge(i,j,res,f,n,lam,Q,check):
    F=f[j]; gram=np.empty((n,4,4),dtype="i8")
    for a in range(4):
        for b in range(a+1):
            gram[:,a,b]=gram[:,b,a]=integer_sums(i,F[:,a]*F[:,b],n)
        gram[:,a,a]+=lam*Q*Q
    rhs=np.stack([integer_sums(i,res*F[:,j],n) for j in range(4)],axis=1)
    approx=np.linalg.solve(gram.astype(float),rhs[:,:,None].astype(float))[:,:,0]*Q
    out=np.rint(approx).astype(np.int64)
    L=65536
    near=np.rint(approx*L).astype(np.int64)
    # ||G^-1||_2 <= 1/(lambda Q^2). The exact integer residual certifies each rounded coefficient.
    G=gram.astype(object);h=rhs.astype(object)
    residual=h*(L*Q)-(G*near[:,None,:].astype(object)).sum(axis=2)
    margin=L//2-abs(near-out*L)
    ambiguous=margin.min(1).astype(object)*(lam*Q*Q)<=abs(residual).sum(1)
    if np.any(ambiguous):out[ambiguous]=bareiss(G[ambiguous],h[ambiguous],Q)
    if check:
        # Independently form every row from grouped observations, then solve as exact integer ratios.
        order=np.argsort(i,kind="stable");idx=i[order]
        cuts=np.flatnonzero(np.r_[True,idx[1:]!=idx[:-1]])
        flat=F[order]
        g2=np.tile(np.eye(4,dtype="i8")*(lam*Q*Q),(n,1,1));h2=np.zeros((n,4),dtype="i8")
        g2[idx[cuts]]+=np.add.reduceat(flat[:,:,None]*flat[:,None,:],cuts,axis=0)
        h2[idx[cuts]]=np.add.reduceat(flat*res[order,None],cuts,axis=0)
        assert np.array_equal(gram,g2) and np.array_equal(rhs,h2)
        assert np.array_equal(out,bareiss(g2.astype(object),h2.astype(object),Q))
    return out,int(ambiguous.sum())

def fit_factor(data, bias, n_users, n_items, regularization, seed):
    users, items, ratings = data.T
    mean, user_bias, item_bias = bias
    rng = np.random.default_rng(seed)
    item_factor = np.rint(rng.normal(0, .15, (n_items, 4)) * Q).astype("i8")
    residual = ratings * Q - mean - user_bias[users] - item_bias[items]
    for _ in range(10):
        user_factor, _ = iridge(users, items, residual, item_factor, n_users, regularization, Q, False)
        item_factor, _ = iridge(items, users, residual, user_factor, n_items, regularization, Q, False)
    return user_factor, item_factor

def components(data,bias,pair):
    u,v=data[:,:2].T;mu,a,b=bias;p,q=pair
    return mu+a[u]+b[v],np.sum(p[u]*q[v],axis=1)

def output(parts,num):
    base,dot=parts
    scaled=rounding(dot*num,32*Q)
    return np.clip(base+scaled,Q,5*Q)

def metrics(pred,truth):
    err=pred-truth*Q
    s1=int(np.abs(err).sum());s2=int(err@err);n=len(err)
    return dict(a=s1,s=s2,RMSE=np.sqrt(s2/n)/Q,MAE=s1/n/Q)

def error_scales(errors):
    """Scale each metric by its best positive value; perfect fits keep loss zero."""
    values = np.asarray(errors, dtype=float)
    positive = np.where(values > 0, values, np.inf)
    scales = positive.min(axis=0)
    return np.where(np.isinf(scales), 1.0, scales)


def choose(menu,modes):
    candidates=[v for v in menu if v["weight"] in modes]
    lo=error_scales([[v["RMSE"],v["MAE"]] for v in menu])
    def key(x):
        rel=np.array([x["RMSE"],x["MAE"]])/lo
        return max(rel),sum(rel),x["weight"],x["l"],x["k"]
    return min(candidates,key=key)
