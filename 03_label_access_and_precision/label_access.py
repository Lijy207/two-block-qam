"""Supplementary Fig. 3. Fixed-order and optimal adaptive label access."""

from fractions import Fraction
from math import gcd,lcm
from functools import reduce
import numpy as np

def ring_weights(n):
    # Solve (3I-S-S^T)w=e0+e1 directly over rational numbers.
    mat=[[Fraction(3*(j==i)-(j==(i-1)%n)-(j==(i+1)%n)) for j in range(n)]
         +[Fraction(i in (0,1))] for i in range(n)]
    for j in range(n):
        val=mat[j][j]
        assert val
        mat[j]=[x/val for x in mat[j]]
        for i in range(n):
            if i!=j and mat[i][j]:
                m=mat[i][j]
                mat[i]=[u-m*v for u,v in zip(mat[i],mat[j])]
    vals=[row[-1] for row in mat]
    mul=lcm(*(v.denominator for v in vals))
    v=[int(i*mul) for i in vals]
    g=reduce(gcd,v)
    return [i//g for i in v]


def solve(n,kind):
    families = ("iid", "blocks", "near", "heterogeneous")
    if not isinstance(kind, str) or kind not in families:
        raise ValueError(f"Unknown ring distribution {kind!r}. Expected one of {', '.join(families)}.")
    weights=ring_weights(n)
    width=sum(weights); threshold=5*width//8+1
    raw=np.arange(1<<n)
    rows=(raw[:,None]>>np.arange(n))&1
    s=rows@weights
    if kind=="iid":
        mass=np.ones(len(raw),dtype=np.int64)
    elif kind=="blocks":
        mass=4**np.sum(rows==np.roll(rows,1,axis=1),axis=1)
    elif kind=="near":
        mass=1+15*(abs(8*s-5*width)<=width).astype(np.int64)
    else:
        p=np.resize([1,8,2,7,4,9],n)
        mass=np.prod(np.where(rows==1,p,10-p),axis=1)
    # ternary state 0 unknown, 1 data bit zero, 2 data bit one.
    stride=3**np.arange(n)
    code=np.arange(3**n)
    tern=(code[:,None]//stride)%3
    known=(tern!=0).sum(axis=1)
    lower=(tern==2)@weights
    upper=lower+(tern==0)@weights
    resolved=(lower>=threshold)|(upper<threshold)
    full_codes=(rows+1)@stride
    prior=np.zeros(len(code),np.int64); prior[full_codes]=mass
    opt=np.zeros_like(prior)
    miss=np.zeros((len(code),n+1),dtype=np.int64)
    chosen=np.full(len(code),-1,dtype=int)
    compatible=np.ones(len(code),dtype=bool)
    for k in range(n-1,-1,-1):
        left=n-k
        for i in np.flatnonzero(known==k):
            js=np.flatnonzero(tern[i]==0)
            a=i+stride[js];b=a+stride[js]
            prior[i]=prior[a[0]]+prior[b[0]]
            assert np.all(prior[a]+prior[b]==prior[i])
            if resolved[i]:continue
            costs=prior[i]+opt[a]+opt[b]
            best=int(costs.argmin());chosen[i]=js[best];opt[i]=costs[best]
            miss[i,0]=prior[i]
            options=miss[a,:left]+miss[b,:left]
            miss[i,1:left+1]=options.min(axis=0)
            # A single tree achieving all deadline targets must be optimal on both children.
            common=np.all(options==miss[i,1:left+1],axis=1)&compatible[a]&compatible[b]
            compatible[i]=bool(common.any())
    # Replay the average-optimal tree independently on every complete labeling.
    counted=0
    for idx,x in enumerate(rows):
        state=0;count=0
        while chosen[state]>=0:
            j=chosen[state];state+=int((1+x[j])*stride[j]);count+=1
        assert bool(lower[state]>=threshold)==bool(s[idx]>=threshold)
        counted+=count*int(mass[idx])
    assert counted==opt[0]
    # The fixed baseline reads the largest weight first, then the smallest
    # node index. Resolve using exactly the same stopping rule as the DP.
    order = sorted(range(n), key=lambda j: (-weights[j], j))
    frequency = [0] * (n + 1)
    for x, total, probability in zip(rows, s, mass):
        lo, hi = 0, width
        for reads, j in enumerate(order, 1):
            if x[j]:
                lo += weights[j]
            else:
                hi -= weights[j]
            if lo >= threshold or hi < threshold:
                assert (lo >= threshold) == (total >= threshold)
                frequency[reads] += int(probability)
                break
    total_mass = sum(frequency)
    assert total_mass == prior[0]
    fixed_mean = Fraction(sum(b * v for b, v in enumerate(frequency)), total_mass)
    fixed_cdf = [Fraction(sum(frequency[:b+1]), total_mass) for b in range(n+1)]
    assert all(fixed_cdf[b] <= 1 - Fraction(int(m), total_mass)
               for b, m in enumerate(miss[0]))
    return {"average_fixed":str(fixed_mean),
            "fixed_completion_by_deadline":[str(v) for v in fixed_cdf],
            "n":n,"family":kind,"labelings":len(raw),"threshold":threshold,"weights":weights,
            "average_optimal":str(Fraction(int(opt[0]),int(prior[0]))),
            "one_tree_optimal_at_all_deadlines":bool(compatible[0]),
            "optimal_completion_by_deadline":[str(1-Fraction(int(m),int(prior[0]))) for m in miss[0]],
            "first_label_mean":int(chosen[0]),"all_inputs_correct":True}
