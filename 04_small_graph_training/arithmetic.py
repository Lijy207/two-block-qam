import numpy as np
ZERO, ONE = -1, -2

class Module:
    def __init__(self,name,widths):
        self.name=name
        self.widths=widths
        self.nin=sum(widths)
        self.ops=[]
        self.outputs=[]
        self.words=[]
        offset=0
        for w in widths:
            self.words.append(list(range(offset,offset+w)))
            offset+=w

    def node(self,op,a,b=0):
        self.ops.append((op,a,b))
        return self.nin+len(self.ops)-1

    def inv(self,a):
        return ONE if a==ZERO else ZERO if a==ONE else self.node("not",a)

    def xor(self,a,b):
        if a==b: return ZERO
        if a==ZERO: return b
        if b==ZERO: return a
        if a==ONE: return self.inv(b)
        if b==ONE: return self.inv(a)
        return self.node("xor",a,b)

    def both(self,a,b):
        if a==ZERO or b==ZERO: return ZERO
        if a==ONE or a==b: return b
        if b==ONE: return a
        return self.node("and",a,b)

    @staticmethod
    def width(a,k,unsigned=False):
        return (a+[ZERO if unsigned else a[-1]]*max(0,k-len(a)))[:k]

    def add(self,a,b,k,sub=False):
        a,b=self.width(a,k),self.width(b,k)
        if sub:
            b=[self.inv(v) for v in b]
        carry=ONE if sub else ZERO
        word=[]
        for i,(x,y) in enumerate(zip(a,b)):
            xy=self.xor(x,y)
            word.append(self.xor(xy,carry))
            if i+1<k:
                carry=self.xor(self.both(x,y),self.both(carry,xy))
        return word

    def mul(self,a,b):
        if len(b)>len(a):
            a,b=b,a
        k=len(a)+len(b)
        acc=[ZERO]*k
        for i,flag in enumerate(b):
            raw=[self.both(x,flag) for x in a]
            row=self.width([ZERO]*i+raw,k)
            acc=self.add(acc,row,k,sub=(i==len(b)-1))
        return acc


def constant(value,width):
    return [ONE if (value>>i)&1 else ZERO for i in range(width)]

def mux(m,flag,yes,no):
    return [m.xor(n,m.both(flag,m.xor(y,n))) for y,n in zip(yes,no)]

def ratio(m,num,den,outw):
    length=max(len(num)+2,len(den)+outw+2)
    z=[ZERO]
    a=m.width(num,length)
    rem=mux(m,num[-1],m.add(z,a,length,True),a)
    quotient=[ZERO]*outw
    for j in reversed(range(outw)):
        trial=m.add(rem,[ZERO]*j+den,length+1,True)
        quotient[j]=m.inv(trial[-1])
        rem=mux(m,quotient[j],trial[:length],rem)
    diff=m.add([ZERO]+rem,den,length+2,True)
    eq=ONE
    for v in diff:eq=m.both(eq,m.inv(v))
    up=m.xor(m.inv(diff[-1]),m.both(eq,m.inv(quotient[0])))
    rounded=m.add(quotient,[up,ZERO],outw)
    return mux(m,num[-1],m.add(z,rounded,outw,True),rounded)

def compile_shape(shape):
    kind,sizes,width,imm=shape
    m=Module(kind,list(sizes));a=m.words
    if kind=="const":out=constant(imm,width)
    elif kind=="shift":out=[ZERO]*imm+a[0]
    elif kind in ("add","sub"):out=m.add(a[0],a[1],width,kind=="sub")
    elif kind=="mul":out=m.mul(a[0],a[1])
    elif kind=="rne":out=ratio(m,a[0],a[1],width)
    elif kind=="shr_even":
        x=a[0];sticky=ZERO
        for v in x[:imm-1]:sticky=m.inv(m.both(m.inv(sticky),m.inv(v)))
        odd_or_sticky=m.inv(m.both(m.inv(sticky),m.inv(x[imm])))
        up=m.both(x[imm-1],odd_or_sticky)
        out=m.add(m.width(x[imm:],width),[up,ZERO],width)
    elif kind=="clip":
        x=a[0];lo=1<<imm;hi=5<<imm
        smaller=m.add(x,constant(lo,len(x)),len(x)+1,True)[-1]
        larger=m.add(constant(hi,len(x)),x,len(x)+1,True)[-1]
        out=mux(m,smaller,constant(lo,width),mux(m,larger,constant(hi,width),m.width(x,width)))
    else:raise ValueError(kind)
    out=m.width(out,width)
    # Discard logic with no fan-out into the result, keeping reachable gate order.
    active={w for w in out if w>=m.nin}
    for i in reversed(range(len(m.ops))):
        if m.nin+i in active:
            op,x,y=m.ops[i]
            if x>=m.nin:active.add(x)
            if op!="not" and y>=m.nin:active.add(y)
    ids={v:v for v in range(m.nin)};compute=[]
    for i,(op,x,y) in enumerate(m.ops,m.nin):
        if i not in active:continue
        t=len(ids);ids[i]=t;left=ids[x]
        if op=="and":compute.append((left,ids[y],t))
        elif op=="xor":compute.extend([(-1,left,t),(-1,ids[y],t)])
        else:compute.extend([(-1,left,t),(-1,-1,t)])
    base=len(ids)
    copies=[(-1,-1,base+j) if v==ONE else (-1,ids[v],base+j) for j,v in enumerate(out) if v!=ZERO]
    return np.array(compute,dtype="<i4").reshape(-1,3),np.array(copies,dtype="<i4").reshape(-1,3),base+width

class Program:
    def __init__(self,name,sizes):
        self.name=name;self.width=list(sizes);self.inputs=len(sizes)
        self.ops=[];self.out=[];self.constants={}
    def emit(self,op,refs,width,imm=0):
        self.ops.append((op,tuple(refs),imm));self.width.append(width)
        return len(self.width)-1
    def const(self,n,w):
        if (n,w) not in self.constants:self.constants[n,w]=self.emit("const",[],w,n)
        return self.constants[n,w]
    def sign(self,a,b,w,minus=False):return self.emit("sub" if minus else "add",[a,b],w)
    def mul(self,a,b):return self.emit("mul",[a,b],self.width[a]+self.width[b])
    def scale(self,a,f):return self.emit("shift",[a],self.width[a]+f,f)
    def div(self,a,b,w):return self.emit("rne",[a,b],w)
    def sum(self,items,w):
        items=list(items)
        while len(items)>1:
            items=[self.sign(items[i],items[i+1],w) if i+1<len(items) else items[i] for i in range(0,len(items),2)]
        return items[0]

def layout(widths,offset=0):
    words=[]
    for w in widths:
        words.append(tuple(range(offset,offset+w)));offset+=w
    return words,offset
