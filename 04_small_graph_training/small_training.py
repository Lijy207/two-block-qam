from pathlib import Path
from fractions import Fraction
from collections import Counter
from itertools import product
import json, hashlib
import numpy as np
from arithmetic import Program, compile_shape, layout
Q=65536
EDGES=((0,0),(0,1),(1,0))
HERE=Path.cwd()
def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build(rounds,edges=EDGES):
    n=max(i for i,j in edges)+1
    m=max(j for i,j in edges)+1
    size=len(edges)
    p=Program("users_then_items",[4]*(size+1))
    def rsum(words,w):return p.sum(words,w)
    def sh(x):return p.scale(x,16)
    def sub(a,b,w):return p.sign(a,b,w,True)
    heads=[p.emit("ge",[i,size],2) for i in range(size)]
    mean=p.div(sh(rsum(heads,max(4,size.bit_length()+1))),p.const(size,max(3,size.bit_length()+1)),18)
    centered=[sub(sh(h),mean,19) for h in heads]
    zero=p.const(0,20)
    groups=([[k for k,e in enumerate(edges) if e[0]==i] for i in range(n)],
            [[k for k,e in enumerate(edges) if e[1]==j] for j in range(m)])
    def degree_ridge(idx):return p.const(len(idx)+5,(len(idx)+5).bit_length()+1)
    bs=[(zero,p.div(rsum([centered[i] for i in idx],21),degree_ridge(idx),20)) for idx in groups[1]]
    def update(idx,their,axis):
        regs=[their[edges[t][axis]] for t in idx]
        their_scale=[q for b,q in regs]
        t=[sub(centered[j],b,21) for j,(b,q) in zip(idx,regs)]
        count=degree_ridge(idx);ss=rsum(their_scale,22);sy=rsum(t,23)
        sqs=[p.mul(x,x) for x in their_scale]
        sx2=rsum([p.const(2*Q*Q,36),*sqs],44)
        sxy=rsum([p.mul(x,y) for x,y in zip(their_scale,t)],44)
        det=sub(p.mul(count,sx2),p.mul(ss,ss),50)
        bnum=sub(p.mul(sy,sx2),p.mul(ss,sxy),69)
        qnum=sh(sub(p.mul(count,sxy),p.mul(ss,sy),51))
        return p.div(bnum,det,20),p.div(qnum,det,20)
    history=[]
    for _ in range(rounds):
        a=[update(idx,bs,1) for idx in groups[0]]
        bs=[update(idx,a,0) for idx in groups[1]]
        history.append([x for pair in (*a,*bs) for x in pair])
    b0,s0=a[-1];b1,s1=bs[-1]
    interaction=p.emit("shr_even",[p.mul(s0,s1)],24,16)
    raw=rsum([mean,b0,b1,interaction],25)
    t=p.sign(p.scale(raw,2),p.const(Q,18),29)
    clipped=p.emit("clip",[t],20,16)
    prob=p.emit("shr_even",[sub(clipped,p.const(Q,18),21)],19,2)
    p.out=history[-1]+[prob]
    return p,history

def ge_shape(shape):
    # Binary comparison implemented by a signed 5-bit ripple subtraction.
    op,widths,outw,imm=shape
    # The top bit of a-b is computed by the generic subtraction library.
    comp,copy,n=compile_shape(("sub",widths,5,0))
    line=next(v for v in copy.tolist() if v[2]==n-1)
    assert line[0]<0 and line[1]>=0
    k=n-5
    return comp,np.array([[-1,line[1],k],[-1,-1,k]],dtype='i4'),k+outw

def write(rounds,edges=EDGES,tag=""):
    p,hist=build(rounds,edges)
    shapes={};table={};calls=[]
    for j,(op,refs,imm) in enumerate(p.ops,p.inputs):
        shape=(op,tuple(p.width[k] for k in refs),p.width[j],imm)
        if shape not in shapes:
            idx=len(shapes);shapes[shape]=idx
            g,cp,w=(ge_shape(shape) if op=="ge" else compile_shape(shape))
            table[f'g{idx}']=g;table[f'c{idx}']=cp;table[f'w{idx}']=np.array(w)
        calls.append([shapes[shape],list(refs),j])
    path=HERE/f'{tag}{rounds}_round_arithmetic_templates.npz'
    np.savez_compressed(path,**table)
    spec=dict(width=p.width,inputs=len(edges)+1,reads=[f"r{i}{j}" for i,j in edges]+["threshold"],calls=calls,out=p.out,
               history=hist,templates=path.name,sha256=file_sha(path),
               schedule='Local compute, XOR and uncompute. Forward blocks, copy output, then reverse the blocks.')
    (HERE/f'{tag}{rounds}_round_wiring.json').write_text(json.dumps(spec,ensure_ascii=False),encoding='utf8')
    return spec

def reference(r,h,rounds,edges=EDGES):
    y=[Q*int(x>=h) for x in r]; mu=round(Fraction(sum(y),len(edges)))
    c=[s-mu for s in y]
    groups=([[k for k,e in enumerate(edges) if e[0]==i] for i in range(max(e[0] for e in edges)+1)],
            [[k for k,e in enumerate(edges) if e[1]==j] for j in range(max(e[1] for e in edges)+1)])
    B=[(0,round(Fraction(sum(c[i] for i in idx),len(idx)+5))) for idx in groups[1]]
    def half(idx,other,axis):
        obs=[other[edges[i][axis]] for i in idx]; N=len(idx)+5
        T=[c[i]-b for i,(b,x) in zip(idx,obs)];x=[v for b,v in obs]
        S=sum(x); D=2*Q*Q+sum(v*v for v in x); e=sum(T);g=sum(v*y for v,y in zip(x,T));det=N*D-S*S
        return round(Fraction(D*e-S*g,det)),round(Fraction(Q*(N*g-S*e),det))
    history=[]
    for it in range(rounds):
        A=[half(idx,B,1) for idx in groups[0]]
        B=[half(idx,A,0) for idx in groups[1]]
        history.append(tuple(q for par in [*A,*B] for q in par))
    p=mu+A[-1][0]+B[-1][0]+round(Fraction(A[-1][1]*B[-1][1],Q))
    return history,max(0,min(Q,p))

def input_planes(cases):
    packed=[]
    for i in range(len(cases[0])):
        for k in range(4):
            packed.append(sum((int(r[i])>>k&1)<<j for j,r in enumerate(cases)))
    return packed

def replay(spec, rounds, edges=EDGES, cases=None, tag=''):
    if cases is None:
        cases = [(*r, h) for r in product(range(1, 6), repeat=3) for h in range(2, 6)]
    refs = [reference(row[:-1], row[-1], rounds, edges) for row in cases]
    full = (1 << len(cases)) - 1
    p = HERE / spec['templates']
    assert spec['sha256'] == file_sha(p)
    leaf = {}
    with np.load(p) as f:
        for l, _, _ in spec['calls']:
            if l not in leaf:
                leaf[l] = (f[f'g{l}'].tolist(), f[f'c{l}'].tolist(), int(f[f'w{l}']))
    words, end = layout(spec['width'])
    outputs, bank = layout([spec['width'][j] for j in spec['out']], end)
    maxscratch = max((w - spec['width'][out] for l, _, out in spec['calls'] for w in [leaf[l][2]]))
    width = bank + maxscratch
    ninputs = 4 * len(cases[0])
    s = [0] * width
    s[:ninputs] = input_planes(cases)
    for ws in outputs:
        for k, i in enumerate(ws):
            s[i] = full // 3 if k % 2 else full
    expected = s.copy()

    def enc(vals, bit):
        return sum(((v >> bit & 1) << j for j, v in enumerate(vals)))
    for k, ws in enumerate(outputs):
        vals = [hist[-1][k] if k < len(hist[-1]) else pr for hist, pr in refs]
        for bit, i in enumerate(ws):
            expected[i] ^= enc(vals, bit)
    counts = Counter()

    history_at = {max(inds): k for k, inds in enumerate(spec['history'])}
    for reverse in (False, True):
        if reverse:
            for ws, j in zip(outputs, spec['out']):
                for src, dst in zip(words[j], ws):
                    s[dst] ^= s[src]
                    counts['cx'] += 1
        for idx, ins, j in reversed(spec['calls']) if reverse else spec['calls']:
            g, cp, w = leaf[idx]
            local = list(range(bank, bank + w - len(words[j]))) + list(words[j])
            inp = [bit for k in ins for bit in words[k]]
            for k, src in enumerate(inp):
                s[bank + k] ^= s[src]
            for a, b, c in g:
                if a >= 0:
                    s[bank + c] ^= s[bank + a] & s[bank + b]
                elif b >= 0:
                    s[bank + c] ^= s[bank + b]
                else:
                    s[bank + c] ^= full
            for a, b, c in cp:
                if b >= 0:
                    s[local[c]] ^= s[local[b]]
                else:
                    s[local[c]] ^= full
            for a, b, c in reversed(g):
                if a >= 0:
                    s[bank + c] ^= s[bank + a] & s[bank + b]
                elif b >= 0:
                    s[bank + c] ^= s[bank + b]
                else:
                    s[bank + c] ^= full
            for k, src in enumerate(inp):
                s[bank + k] ^= s[src]
            counts['cx'] += 2 * len(inp) + 2 * sum((a < 0 <= b for a, b, c in g)) + sum((b >= 0 for a, b, c in cp))
            counts['ccx'] += 2 * sum((a >= 0 for a, b, c in g))
            counts['x'] += 2 * sum((b < 0 for a, b, c in g)) + sum((b < 0 for a, b, c in cp))
            if not reverse and j in history_at:
                t = history_at[j]
                for h, slot in enumerate(spec['history'][t]):
                    vals = [states[t][h] for states, pr in refs]
                    assert all((s[wire] == enc(vals, bit) for bit, wire in enumerate(words[slot])))
    assert s == expected
    return dict(rounds=rounds, n_cases=len(cases), width=width, counts=dict(counts),
                all_round_states_verified=True, returned_initial_inputs_and_clean_work=True)
