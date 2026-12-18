"""Reversible bit operations and exact rounded two-block loss model."""

from decimal import Decimal,localcontext
from itertools import product
from collections import Counter
import numpy as np

SMOOTH = {1: '1', 9: '.25', 10: '.5', 11: '.75', 12: '1.25', 13: '1.5', 14: '2', 15: '3'}
GROUPS = (((0, 1), (2, 3, 4)), ((0, 2), (1, 3), (4,)))
PARTNERS = (((0, 1), (0, 1, 2)), ((0, 1), (0, 1), (1,)))

def integer_loss(m, error):
    e = np.asarray(error)
    a = np.abs(e)
    if m == 0: return e * e
    if m == 1: return a
    if m in (2, 7):
        d = 1 if m == 2 else 2
        return np.where(a <= d, e*e, 2*d*a-d*d)
    if m == 3: return np.where(e > 0, 3*a, a)
    if m == 4: return np.where(e < 0, 3*a, a)
    if m == 5: return np.where(e > 0, 2*e*e, e*e)
    if m == 6: return np.minimum(e*e, 4)
    raise ValueError(m)


def cost(i,r,pred):
    if i in SMOOTH:
        d=Decimal(SMOOTH[i]); return d*((d*d+Decimal((r-pred)**2)).sqrt()-d)
    return Decimal(int(integer_loss(i if i==0 else i-1,r-pred)))


def statistics(profile,places):
    with localcontext() as ctx:
        ctx.prec=90
        return [int(((cost(profile,r,2)-cost(profile,r,4))*(1<<places)).to_integral_value()) for r in range(1,6)]


def quant_table(words,f):
    numbers=np.arange(216)
    coefficients=np.r_[0,words]
    total=sum(coefficients[(numbers//6**k)%6] for k in range(3))
    return (total>(1<<f)).astype(int)


def reference_table(profile,decimal_precision):
    # Compare the two original objective values for each possible active subset (at most 3 entries).
    with localcontext() as ctx:
        ctx.prec=decimal_precision
        answers=np.zeros(216,dtype=int)
        for ratings in product(range(6),repeat=3):
            on=Decimal(1);off=Decimal(0)
            for raw in ratings:
                if raw:
                    on+=cost(profile,raw,4);off+=cost(profile,raw,2)
            answers[sum(y*6**k for k,y in enumerate(ratings))]=off-on>Decimal('1e-45')
        return answers


def model(rows,lookup):
    v=np.ones((len(rows),3),dtype=int)
    for _ in range(4):
        for groups,partners in zip(GROUPS,PARTNERS):
            computed=[]
            for idx,cols in zip(groups,partners):
                active=rows[:,idx]*v[:,cols]
                computed.append(lookup[active@6**np.arange(len(cols))])
            v=np.column_stack(computed)
            if len(groups)==2:u=v
    return np.column_stack((u,v,u[:,0]*v[:,2]))


def intbits(column):
    return int.from_bytes(np.packbits(column,bitorder='little').tobytes(),'little')


def set_word(wires,keys,values):
    for j,line in enumerate(keys):wires[line]=intbits((values>>j)&1)


def hw(wire):return {1:'x',2:'cx',3:'ccx'}[len(wire)]


def depth(gates,w):
    levels=[0]*w;c=Counter()
    for p in gates:
        d=1+max(levels[x] for x in p)
        for x in p:levels[x]=d
        c[hw(p)]+=1
    return dict(gates=len(gates),by_gate=dict(c),depth=max(levels),qubits=w)


def execute(state,gates,mask):
    for pins in gates:
        if len(pins)==1:state[pins[0]]^=mask
        elif len(pins)==2:state[pins[1]]^=state[pins[0]]
        else:state[pins[2]]^=state[pins[0]]&state[pins[1]]

