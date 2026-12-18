"""Fig. 4e,f. Four-sweep quantized penalty training, column loading and gate cancellation."""

from collections import defaultdict
from functools import lru_cache
import numpy as np
from model_bits import hw
COEFF=((0, 0), (999, 0), (2000, 0), (0, 1000), None, (1000, 1000), (1999, 0), (750, 250), (2999, 0), (250, 750), (0, 333), (333, 667), (100, 333), (500, 333), (875, 375), (499, 500))
K=4
T=4

class Logic:
    """Synthesize clean Boolean arithmetic, then inverse its temporary wires."""
    ZERO = -1
    ONE = -2

    def __init__(self):
        self.width = 0
        self.gates = []
        self.cache = {}

    def alloc(self, width):
        start = self.width
        self.width += width
        return list(range(start, self.width))

    def negate(self, a):
        if a == self.ZERO:
            return self.ONE
        if a == self.ONE:
            return self.ZERO
        key = ('not', a)
        if key not in self.cache:
            t, = self.alloc(1)
            self.gates.extend([('x', t), ('cx', a, t)])
            self.cache[key] = t
        return self.cache[key]

    def binary(self, op, a, b):
        if b < a:
            a, b = b, a
        if op == 'xor':
            if a == b:
                return self.ZERO
            if a == self.ZERO:
                return b
            if a == self.ONE:
                return self.negate(b)
        else:
            if a == self.ZERO or b == self.ZERO:
                return self.ZERO
            if a == self.ONE or a == b:
                return b
        key = (op, a, b)
        if key not in self.cache:
            t, = self.alloc(1)
            if op == 'xor':
                self.gates.extend([('cx', a, t), ('cx', b, t)])
            else:
                self.gates.append(('ccx', a, b, t))
            self.cache[key] = t
        return self.cache[key]

    def add(self, a, b):
        carry = self.ZERO
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            d = self.binary('xor', x, y)
            out.append(self.binary('xor', d, carry))
            if i + 1 < len(a):
                carry = self.binary('xor', self.binary('and', x, y),
                                    self.binary('and', d, carry))
        return out

    def less_than(self, a, b):
        borrow = self.ZERO
        for x, y in zip(a, b):
            same = self.negate(self.binary('xor', x, y))
            borrow = self.binary('xor', self.binary('and', self.negate(x), y),
                                 self.binary('and', same, borrow))
        return borrow


def penalty(m,j):
    if m==4:return 1000*max(0,2*j-1)
    a,b=COEFF[m];return a*j+b*j*j


def slopes(tag,f):
    return [((penalty(tag,j)-penalty(tag,j-1))*(1<<f)+500)//1000 for j in range(1,K+1)]


def kernel(n,k,f,addr):
    l=Logic();hm=(n+1)*k*k;cm=(n+1)*4*k
    b=4+f
    d=dict(label=l.alloc(addr),decoder=l.alloc(addr-1),delta=[l.alloc(b) for _ in range(k)],
           H=l.alloc(hm.bit_length()),C=l.alloc(cm.bit_length()),sign=l.alloc(1),out=l.alloc(k.bit_length()+1))
    width=max((2*k-1)*(hm<<f)+(1<<b)-1,2*(cm<<f)).bit_length()
    def pad(x):return (x+[l.ZERO]*width)[:width]
    compare=pad([l.ZERO]*(f+1)+d['C'])
    accepted=[]
    for j in range(1,k+1):
        target=pad(d['delta'][j-1])
        for bit in range((2*j-1).bit_length()):
            if (2*j-1)>>bit&1:target=l.add(target,pad([l.ZERO]*(bit+f)+d['H']))
        accepted.append(l.less_than(target,compare))
    sign=l.binary('and',accepted[0],d['sign'][0])
    writes=[]
    for j,flag in enumerate(accepted,1):
        for bbit,q in enumerate(d['out'][:-1]):
            if (j^(j-1))>>bbit&1:writes.append(('cx',flag,q))
    writes.append(('cx',sign,d['out'][-1]))
    return d,l.gates+writes+l.gates[::-1],l.width


class Full:
    def __init__(self,n,K,T,f,addr):
        self.n,self.K,self.T=n,K,T
        self.local,self.kernel,_=kernel(n,K,f,addr)
        l=self.l=Logic()
        b=len(self.local['delta'][0])
        self.shared={'label':l.alloc(addr),'decoder':l.alloc(addr-1),
                     'delta':[l.alloc(b) for j in range(K)]}
        self.edges=[[l.alloc(5) for j in range(n+1)] for i in range(n)]
        self.zero,self.one=l.alloc(2)
        width=K.bit_length()+1
        self.initial_v=[l.alloc(width) for j in range(n+1)]
        self.history=[([l.alloc(width) for i in range(n)], [l.alloc(width) for j in range(n+1)])
                      for t in range(T)]
        self.out=[l.alloc(width) for j in range(2*n+1)]
        self.bit=l.alloc(1)[0]
        self.low=l.width
        self.peak=l.width
        self.body=[('x',self.one)]+[('x',v[0]) for v in self.initial_v]
        v=self.initial_v
        for u,v_next in self.history:
            for row,output in zip(self.edges,u):
                self.update(list(zip(row,v)),output)
            for j,output in enumerate(v_next):
                self.update([(self.edges[i][j],u[i]) for i in range(n)],output)
            v=v_next
        self.copy=[('cx', a,b) for src,dst in zip(u+v,self.out) for a,b in zip(src,dst)]
        self.reset()
        def nonzero(v):
            zero=l.ONE
            for a in v[:-1]:
                zero=l.binary('and',zero,l.negate(a))
            return l.negate(zero)
        sign=l.negate(l.binary('xor',u[-1][-1],v[-1][-1]))
        nz=l.binary('and',nonzero(u[-1]),nonzero(v[-1]))
        mark=l.binary('and',sign,nz)
        self.copy += l.gates+[('cx',mark,self.bit)]+l.gates[::-1]
        self.peak=max(self.peak,l.width)

    def reset(self):
        self.l.width=self.low
        self.l.gates=[]
        self.l.cache={}

    def update(self, pairs, targetout):
        self.reset()
        l=self.l
        def pad(a,w):
            return (a+[l.ZERO]*w)[:w]
        def unsigned_mult(a,b,w):
            product=[l.ZERO]*w
            for i, bit in enumerate(a):
                term=[l.binary('and',bit,j) for j in b]
                product=l.add(product,pad([l.ZERO]*i+term,w))
            return product
        def signed(x,s,w):
            return l.add([l.binary('xor',bit,s) for bit in x],pad([s],w))
        hw=len(self.local['H']); cw=len(self.local['C'])+1
        HH=[l.ZERO]*hw;CC=[l.ZERO]*cw
        for edge,other in pairs:
            mask,mag,neg=edge[0],edge[1:4],edge[4]
            a=[l.binary('and',mask,b) for b in other[:-1]]
            HH=l.add(HH,unsigned_mult(a,a,hw))
            C=unsigned_mult(a,mag,cw)
            sg=l.binary('xor',other[-1],neg)
            CC=l.add(CC,signed(C,sg,cw))
        abs_C=signed(CC,CC[-1],cw)[:-1]
        fix=lambda vec:[self.zero if x==l.ZERO else self.one if x==l.ONE else x for x in vec]
        mapping={}
        for src,dst in [(self.local['H'],fix(HH)),(self.local['C'],fix(abs_C)),
                        (self.local['sign'],fix([CC[-1]])),(self.local['out'],targetout)]:
            mapping.update(zip(src,dst))
        for x,y in zip(self.local['delta'],self.shared['delta']):
            mapping.update(zip(x,y))
        flat=[]
        for g,*wires in self.kernel:
            for w in wires:
                if w not in mapping:
                    mapping[w]=l.alloc(1)[0]
            flat.append((g,*[mapping[w] for w in wires]))
        self.peak=max(self.peak,l.width)
        self.body += l.gates + flat + l.gates[::-1]

    def compiled(self, selector_ops):
        return selector_ops+self.body+self.copy+self.body[::-1]+selector_ops[::-1]


def prefix(c,f,num):
    out=[];idx=c.shared['label'];anc=c.shared['decoder']
    for m in range(1,num):
        masks=[('x',q) for i,q in enumerate(idx) if not m>>i&1]
        chain=[('ccx',idx[0],idx[1],anc[0])]
        chain+= [('ccx',anc[i-2],idx[i],anc[i-1]) for i in range(2,len(idx))]
        writes=[('cx',anc[-1],q) for x,w in zip(slopes(m,f),c.shared['delta']) for j,q in enumerate(w) if x>>j&1]
        out+=masks+chain+writes+chain[::-1]+masks[::-1]
    return out


def write_product(controls,target,scratch):
    if len(controls)<=2:return [tuple(controls)+(target,)]
    chain=[(controls[0],controls[1],scratch[0])]
    for i in range(2,len(controls)-1):
        chain.append((scratch[i-2],controls[i],scratch[i-1]))
    return chain+[(chain[-1][-1],controls[-1],target)]+chain[::-1]


def bill(ops):
    times={};ccx=0
    for op in ops:
        t=max(times.get(q,0) for q in op)+1
        for q in op:times[q]=t
        ccx+=len(op)==3
    return len(ops),max(times.values(),default=0),ccx


@lru_cache(maxsize=180)
def compile_abstract(rows,k,width):
    scratch=list(range(k+width,k+width+k-1))
    values=[sum(((row>>j)&1)<<i for i,row in enumerate(rows)) for j in range(width)]
    high=(1<<(1<<k))-1
    best=None;opts=[]
    for pol in range(1<<k):
        address=[sum(((((i^pol)>>j)&1)<<i) for i in range(1<<k)) for j in range(k)]
        toggles=[(j,) for j in range(k) if pol>>j&1]
        atoms={high:()};signals={};pairs={}
        def add(v,controls):
            if not v:return
            if v in atoms:
                if (len(controls),controls)<(len(atoms[v]),atoms[v]):atoms[v]=controls
                return
            for u in atoms:
                key=u^v
                if key and key not in pairs:pairs[key]=(u,v)
            atoms[v]=controls
        def add_wire(q,value):
            add(value,(q,))
            for v,j in signals.items():add(value&v,tuple(sorted((q,j))))
            if value:signals.setdefault(value,q)
        for j,val in enumerate(address):add_wire(j,val)
        def fallback(val,q):
            coeff=[val>>i&1 for i in range(1<<k)]
            coeff=[coeff[x^pol] for x in range(1<<k)]
            for i in range(k):
                for j in range(1<<k):
                    if j>>i&1:coeff[j]^=coeff[j^(1<<i)]
            return [g for j,c in enumerate(coeff) if c for g in write_product([b for b in range(k) if j>>b&1],q,scratch)]
        def expression(v,q):
            if v==0:return []
            if v in atoms:return [atoms[v]+(q,)]
            if v in pairs:return [atoms[h]+(q,) for h in pairs[v]]
            for u in atoms:
                if v^u in pairs:return [atoms[h]+(q,) for h in (u,*pairs[v^u])]
            raw=fallback(v,q)
            if len(raw)<=4:return raw
            for u in pairs:
                if v^u in pairs:return [atoms[h]+(q,) for h in (*pairs[u],*pairs[v^u])]
            return raw
        out=toggles.copy();remaining=set(range(width))
        while remaining:
            menu=[]
            for idx in sorted(remaining):
                op=expression(values[idx],k+idx)
                menu.append((len(op),sum(len(g)==3 for g in op),idx,op))
            _,_,j,ops=min(menu)
            remaining.remove(j);out.extend(ops);add_wire(k+j,values[j])
        out.extend(toggles)
        stats=bill(out);opts.append(stats)
        if best is None or stats<best[0]:best=stats,out,pol
    return best[1],dict(polarity=best[2],all_options=opts)


def compile_table(table,addr,targets,temporary):
    nr=1<<len(addr)
    rows=tuple(sum(int(v)<<j for j,v in enumerate(ww)) for ww in table)
    rows=rows+(rows[0],)*(nr-len(rows))
    ref,info=compile_abstract(rows,len(addr),len(targets))
    wires=list(addr)+list(targets)+list(temporary)
    ops=[tuple(wires[q] for q in gate) for gate in ref]
    return ops,info


def cancel(gates):
    """Delete equal involutions separated only by commuting gates."""
    active=[];written=defaultdict(list);read=defaultdict(list);same=defaultdict(list)
    def latest(stack):
        while stack and not active[stack[-1]]:stack.pop()
        return stack[-1] if stack else -1
    for i,op in enumerate(gates):
        target=op[-1];controls=op[:-1];name=tuple(sorted(controls))+(target,)
        old=latest(same[name])
        if old>=0 and latest(read[target])<=old and all(latest(written[x])<=old for x in controls):
            active[old]=False;active.append(False)
        else:
            active.append(True);same[name].append(i);written[target].append(i)
            for x in controls:read[x].append(i)
    return [t for t,b in zip(gates,active) if b]


def compile_penalty(f, count, addr, precision_audit=False, reduce=True):
    """Compile the published reduced circuit or the separately reported Q9 audit."""
    mod = Full(2, K, T, f, addr)
    original = [tuple(op[1:]) for op in prefix(mod, f, count)]
    if precision_audit:
        assert (f,count,addr) == (9,16,4)
        gates = mod.compiled([(hw(op), *op) for op in original])
        return [tuple(op[1:]) for op in gates], mod
    table = [[(v >> j) & 1 for v in slopes(i,f) for j in range(4+f)] for i in range(count)]
    column, _ = compile_table(table,mod.shared['label'],sum(mod.shared['delta'],[]),mod.shared['decoder'])
    loader = min((original,column),key=bill)
    gates = [tuple(op[1:]) for op in mod.compiled([(hw(op), *op) for op in loader])]
    return (cancel(cancel(gates)) if reduce else gates), mod

def reference_grid_sweeps(x,table,S):
    # Independent direct minimization over all nine integer choices per scalar.
    grid=np.array([0,1,-1,2,-2,3,-3,4,-4])
    v=np.ones((len(x),3),dtype=int)
    def best(xj,other):
        residual=xj[:,None,:]-grid[None,:,None]*other[:,None,:]
        return grid[np.argmin(S*(residual**2).sum(axis=2)+np.array(table)[abs(grid)],axis=1)]
    for _ in range(T):
        u=np.column_stack((best(x[:,0:2],v[:,0:2]),best(x[:,2:5],v)))
        v=np.column_stack((best(x[:,[0,2]],u),best(x[:,[1,3]],u),best(x[:,4:5],u[:,1:2])))
    return np.column_stack((u,v))

