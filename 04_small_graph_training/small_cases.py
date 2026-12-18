from itertools import product
import numpy as np
edges=tuple((u,i) for u in range(6) for i in range(6) if (u,i)!=(5,5))
cases=set()
for rflip,cflip,noise in product((2,3,4),(2,3,4),(False,True)):
    values=[5 if ((u<rflip)==(i<cflip)) else 1 for u,i in edges]
    if noise:values[0]=2
    for h in range(2,6):cases.add((*values,h))
rng=np.random.default_rng(267)
for _ in range(16):
    row=tuple(map(int,rng.integers(1,6,len(edges))))
    cases.add((*row,int(rng.integers(2,6))))
cases=sorted(cases)
