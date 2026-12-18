"""Fig. 4d. Local subset update circuit for the 2 by 3 loss family."""

from functools import lru_cache,reduce
from itertools import combinations
from types import SimpleNamespace
from collections import Counter,defaultdict
from operator import xor as XOR
from model_bits import statistics,depth

def bits(v):
    while v:
        k=v&-v;yield k.bit_length()-1;v-=k


class StructuralGraph:
    """Share syntactically identical XOR parities and AND gates."""
    # A linear form is a bitset. Bit zero is constant, others index wires.
    def __init__(self, n):
        self.n = n
        self.nodes = []
        self.index = {}
        self.linear = set()
        self.forms = {}

    def mul(self,a,b):
        f=(a&1)*(b&1)
        if a&1:f^=b&~1
        if b&1:f^=a&~1
        a&=~1;b&=~1
        if not a or not b:return f
        if a==b:return f^a
        key=(a,b) if a<b else (b,a)
        i=self.index.get(key)
        if i is None:
            i=self.n+len(self.nodes)+1;self.index[key]=i;self.nodes.append(key)
        return f^(1<<i)

    def table(self,params,data,width,order):
        # Independent bit order per candidate; constant tables and repeated cofactors collapse.
        size=1<<len(params)
        assert len(data)==size
        perm=[sum((i>>j&1)<<k for k,j in enumerate(order)) for i in range(size)]
        packed=[sum(((val>>b)&1)<<j for val,j in zip(data,perm)) for b in range(width)]
        variable=[params[j] for j in order]
        @lru_cache(None)
        def rec(n,word):
            if word==0:return 0
            half=1<<(n-1) if n else 0
            if not n:return 1
            mask=(1<<half)-1
            if word==(mask|(mask<<half)):return 1
            lo,hi=word&mask,word>>half
            left=rec(n-1,lo)
            if hi==lo:return left
            return left^self.mul(variable[n-1],left^rec(n-1,hi))
        return [rec(len(params),p) for p in packed]


    def pack(self,mask):
        if mask.bit_count()<=4:return mask
        if mask not in self.forms:
            j=len(self.nodes)
            self.nodes.append((mask,0));self.linear.add(j)
            self.forms[mask]=1<<(self.n+1+j)
        return self.forms[mask]


def live(g,outs):
    used=set()
    for v in outs:used.update(bits(v>>1))
    for j in range(len(g.nodes)-1,-1,-1):
        if j+g.n not in used:continue
        for v in g.nodes[j]:used.update(bits(v>>1))
    return [j for j in range(len(g.nodes)) if j+g.n in used]


def lower(inputs,operations,outputs,central,slack):
    """Return compute, read, output IDs, total width, and an accounting record.

    A source can be destructively updated iff it is at its last logical use and
    the successor is its XOR with a function independent of that wire. Applying
    the emitted compute gates in reverse subsequently restores its old value.
    """
    order=list(operations)
    needed={pin for op in central for pin in op[:-1]}
    live=set()
    for q in reversed(order):
        if q in needed:
            live.add(q)
            needed.update(u for term in operations[q] for u in term)
    inner={u for q in live for term in operations[q] for u in term}
    leaves=live-inner
    read=[]
    for op in central:
        if len(op)==2 and op[0] in leaves:
            read.extend(tuple(term)+(op[-1],) for term in operations[op[0]])
        else:
            read.append(op)
    last={}
    for q in order:
        if q in live and q not in leaves:
            for t in operations[q]:
                for u in t:last[u]=q
    for op in read:
        for u in op[:-1]:last[u]=-1
    physical={q:q for q in range(inputs)}
    forward=[]
    ready=defaultdict(int)
    width=inputs
    folds=0
    def end_of(ops):
        local={}
        for gate in ops:
            tick=max(local.get(x,ready[x]) for x in gate)+1
            for x in gate:local[x]=tick
        return tick
    for q in order:
        if q not in live or q in leaves:continue
        terms=operations[q]
        controls=Counter(u for t in terms for u in t)
        translated=[tuple(physical[u] for u in t) for t in terms]
        ref=[t+(width,) for t in translated]
        possible=[]
        for j,t in enumerate(terms):
            if len(t)!=1:continue
            u=t[0]
            if u<inputs or last[u]!=q or controls[u]!=1:continue
            storage=physical[u]
            candidate=[tt+(storage,) for k,tt in enumerate(translated) if k!=j]
            if not candidate:continue
            tick=end_of(candidate)
            if slack is None or tick<=end_of(ref)+slack:
                possible.append((tick,storage,candidate))
        if possible:
            _,target,best=min(possible);folds+=1
        else:
            target=width;width+=1;best=ref
        physical[q]=target
        for op in best:
            assert len(op)==len(set(op))
            now=max(ready[u] for u in op)+1
            for u in op:ready[u]=now
            forward.append(op)
    physical.update({q:width+i for i,q in enumerate(outputs)})
    new_outputs=[physical[q] for q in outputs]
    copy=[tuple(physical[q] for q in op) for op in read]
    return forward,copy,new_outputs,width+len(outputs),dict(folded=folds,dead=len(order)-len(live),directly_deposited=len(leaves))


def pack(gates):
    # A use as control commutes with other reads of that wire; XOR writes to
    # the same target commute. Any role change depends on the preceding group.
    role={};end=defaultdict(int);barrier=defaultdict(int);busy=defaultdict(int)
    buckets=defaultdict(list)
    for g in gates:
        earliest=0;blocked=0
        for j,q in enumerate(g):
            r=j==len(g)-1
            if role.get(q)!=r:
                barrier[q]=end[q];role[q]=r
            earliest=max(earliest,barrier[q]);blocked|=busy[q]
        feasible=~(blocked>>earliest)
        bit=earliest+(feasible&-feasible).bit_length()-1
        buckets[bit].append(g)
        for q in g:
            busy[q]|=1<<bit;end[q]=max(end[q],bit+1)
    out=[gate for i in sorted(buckets) for gate in buckets[i]]
    return out


def input_layout(f, addr):
    """Five descriptor words, six mask bits and six raw three-bit cells."""
    widths = [addr] + [6 + f] * 5 + [6] + [3] * 6
    words = []
    offset = 0
    for width in widths:
        words.append(list(range(offset, offset + width)))
        offset += width
    return SimpleNamespace(nin=offset, words=words)

def cached_lower(g,outs):
    """Keep each reused affine control on its own line, then fold last-use lines."""
    ops={}
    ids={1<<j:j-1 for j in range(1,g.n+1)}
    def emit(terms):
        w=g.n+len(ops);ops[w]=terms;return w
    def terms(mask):
        result=[()] if mask&1 else []
        result.extend((ids[1<<i],) for i in bits(mask) if i)
        return result
    def wire(mask):
        if mask not in ids:ids[mask]=emit(terms(mask))
        return ids[mask]
    for j in live(g,outs):
        a,b=g.nodes[j];key=1<<(g.n+1+j)
        if j in g.linear:ids[key]=wire(a)
        else:ids[key]=emit([(wire(a),wire(b))])
    source=[wire(o) for o in outs]
    target=[g.n+len(ops)+i for i in range(len(outs))]
    pre,cp,loc,width,_=lower(g.n,ops,target,list(zip(source,target)),None)
    # Give the caller a contiguous six-wire dirty XOR target immediately after the inputs.
    remap={q:g.n+i for i,q in enumerate(loc)}
    remap.update({q:q+len(outs) for q in range(g.n,loc[0])})
    seq=[tuple(remap.get(w,w) for w in op) for op in pre+cp+pre[::-1]]
    return seq,width


def compile_model(f,count,addr,anchor,sweeps=2):
    model=input_layout(f,addr)
    g=StructuralGraph(model.nin);bit=lambda w:1<<(w+1)
    label=[bit(w) for w in model.words[0]]
    cellids=(0,1,3,4,5)
    sel={};active=[]
    def mul(a,b):return g.pack(g.mul(a,b))
    for k,j in enumerate(cellids):
        rb=[bit(w) for w in model.words[7+j]]
        legal=g.table(rb,[int(v<5) for v in range(8)],1,(0,1,2))[0]
        active.append(mul(legal,bit(model.words[6][j])))
        for v in range(5):
            # Invalid raw codes cannot be active. Their classification is irrelevant.
            sel[k,v]=g.pack(g.table(rb,[int(min(x,4)==v) for x in range(8)],1,(0,1,2))[0])
    tw=[statistics(j if j<count else 0,f) for j in range(1<<addr)]
    @lru_cache(None)
    def classfn(profilebits):
        return g.pack(g.table(label,[(profilebits>>v)&1 for v in range(1<<addr)],1,tuple(range(addr)))[0])
    @lru_cache(None)
    def indicator(cells):
        # Multilinear coefficient for one subset of physically observed partners.
        @lru_cache(None)
        def rec(ratings):
            n=len(ratings)
            if n==len(cells):
                fn=0
                for l,weights in enumerate(tw):
                    parity=0
                    for size in range(1,n+1):
                        for subset in combinations(ratings,size):parity^=int(sum(weights[v] for v in subset)>1<<f)
                    fn|=parity<<l
                return classfn(fn)
            choices=[rec(ratings+(v,)) for v in range(5)]
            ref=choices[anchor];by={}
            for v,z in enumerate(choices):
                change=z^ref
                if change:by[change]=by.get(change,0)^sel[cells[n],v]
            return g.pack(reduce(XOR,(mul(flag,delta) for delta,flag in by.items()),ref))
        return rec(())
    def update(cells,partners):
        tags=[mul(active[k],w) for k,w in zip(cells,partners)]
        val=0
        for size in range(1,len(cells)+1):
            for ix in combinations(range(len(cells)),size):
                coeff=indicator(tuple(cells[i] for i in ix));term=coeff
                if coeff:
                    for i in ix:term=mul(term,tags[i])
                    val^=term
        return g.pack(val)
    v=[1]*3
    for _ in range(sweeps):
        a,b=update((0,1),v[:2]),update((2,3,4),v)
        v=[update((0,2),(a,b)),update((1,3),(a,b)),update((4,),(b,))]
    outputs=[a,b,*v,mul(a,v[-1])]
    seq,width=cached_lower(g,outputs)
    # Depth schedule can move commuting gates across the shared readout barrier.
    seq=min((seq,pack(seq),pack(seq[::-1])),key=lambda p:depth(p,width)["depth"])
    return seq,width,model

