"""Signed loss differences, reversible training and native gate scheduling."""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np


BITS = 6
ZERO = -1
ONE = -2
ADDR = 4
INVERTED_ONE = (-1, True)
INVERTED_ZERO = (-1, False)


def _arithmetic_array(values):
    """Promote discrete scores before subtraction, preserving real-valued loss inputs."""
    values = np.asarray(values)
    if values.dtype.kind in 'biu':
        return values.astype('int64', copy=False)
    return values


def model_loss(m, error):
    e = _arithmetic_array(error)
    a = np.absolute(e)
    if m == 0:
        return e * e
    if m == 1:
        return a
    if m in (2, 7):
        d = 1 if m == 2 else 2
        return np.where(a <= d, e * e, 2 * d * a - d * d)
    if m == 3:
        return np.where(e > 0, 3 * a, a)
    if m == 4:
        return np.where(e < 0, 3 * a, a)
    if m == 5:
        return np.where(e > 0, 2 * e * e, e * e)
    if m == 6:
        return np.minimum(e * e, 4)
    raise ValueError(m)


def loss(tag, e):
    if tag == 8:
        e = _arithmetic_array(e)
        return 2 * np.maximum(2 * e - 1, 0) + np.maximum(-2 * e - 1, 0)
    return 2 * model_loss(tag, e)


def reference(R, M, tag, T):
    R = _arithmetic_array(R)
    n, nr, nc = R.shape
    v = np.ones((n, nc), dtype=int)
    off = loss(tag, R - 2)
    for _ in range(T):
        u = 2 + (M * loss(tag, R - 2 - 2 * v[:, None, :])).sum(2) < (M * off).sum(2)
        v = 2 + (M * loss(tag, R - 2 - 2 * u[:, :, None])).sum(1) < (M * off).sum(1)
    return np.column_stack([u, v, u[:, 0] & v[:, -1]])


def profiles(active):
    return [[int(x) for x in loss(i if i < active else 0, np.arange(1, 6) - 2) - loss(i if i < active else 0, np.arange(1, 6) - 4)] for i in range(16)]


class Module:

    def __init__(self, name, widths):
        self.name = name
        self.widths = widths
        self.nin = sum(widths)
        self.ops = []
        self.outputs = []
        self.words = []
        offset = 0
        for w in widths:
            self.words.append(list(range(offset, offset + w)))
            offset += w

    def node(self, op, a, b=0):
        self.ops.append((op, a, b))
        return self.nin + len(self.ops) - 1

    def inv(self, a):
        return ONE if a == ZERO else ZERO if a == ONE else self.node('not', a)

    def xor(self, a, b):
        if a == b:
            return ZERO
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == ONE:
            return self.inv(b)
        if b == ONE:
            return self.inv(a)
        return self.node('xor', a, b)

    def both(self, a, b):
        if a == ZERO or b == ZERO:
            return ZERO
        if a == ONE or a == b:
            return b
        if b == ONE:
            return a
        return self.node('and', a, b)

    @staticmethod
    def width(a, k, unsigned=False):
        return (a + [ZERO if unsigned else a[-1]] * max(0, k - len(a)))[:k]

    def add(self, a, b, k, sub=False):
        a, b = (self.width(a, k), self.width(b, k))
        if sub:
            b = [self.inv(v) for v in b]
        carry = ONE if sub else ZERO
        word = []
        for i, (x, y) in enumerate(zip(a, b)):
            xy = self.xor(x, y)
            word.append(self.xor(xy, carry))
            if i + 1 < k:
                carry = self.xor(self.both(x, y), self.both(carry, xy))
        return word

    def mul(self, a, b):
        if len(b) > len(a):
            a, b = (b, a)
        k = len(a) + len(b)
        acc = [ZERO] * k
        for i, flag in enumerate(b):
            raw = [self.both(x, flag) for x in a]
            row = self.width([ZERO] * i + raw, k)
            acc = self.add(acc, row, k, sub=i == len(b) - 1)
        return acc

def constant(value, width):
    return [ONE if value >> i & 1 else ZERO for i in range(width)]


def train_from_differences(m, nr, nc, rounds, deltas, frac=0):
    """Train and query given a signed loss difference per observation slot."""
    ne = nr * nc
    width = ((32 * max(nr, nc) + 2) * (1 << frac)).bit_length() + 1

    def best(indices, other):
        accum = constant(0, width)
        for idx, flag in zip(indices, other):
            term = [m.both(flag, b) for b in deltas[idx]]
            accum = m.add(accum, term, width)
        return m.add(constant(1 << frac, width), accum, width, sub=True)[-1]
    v = [ONE] * nc
    for _ in range(rounds):
        u = [best(range(i * nc, (i + 1) * nc), v) for i in range(nr)]
        v = [best(range(j, ne, nc), u) for j in range(nc)]
    return [[x] for x in [*u, *v, m.both(u[0], v[-1])]]


def compile_body(nr, nc, rounds, frac=0):
    ne = nr * nc
    bits = BITS + frac
    m = Module('two-level-ratings', [ADDR] + [bits] * 5 + [ne] + [3] * ne)
    words, valid, ratings = (m.words[1:6], m.words[6], m.words[7:])
    deltas = []
    for mask, r in zip(valid, ratings):
        flags = []
        for s in range(5):
            flag = mask
            for i, wire in enumerate(r):
                flag = m.both(flag, wire if s >> i & 1 else m.inv(wire))
            flags.append(flag)
        delta = [ZERO] * bits
        for word, flag in zip(words, flags):
            delta = [m.xor(x, m.both(flag, y)) for x, y in zip(delta, word)]
        deltas.append(delta)
    m.outputs = train_from_differences(m, nr, nc, rounds, deltas, frac)
    return m


def size(m):
    return m.nin + len(m.ops) + len(m.outputs) + ADDR - 1


def shortest(tags):
    start = 15

    @lru_cache(None)
    def rec(cur, remaining):
        if not remaining:
            return ((cur ^ start).bit_count(), ())
        scores = []
        for i in remaining:
            k, order = rec(i, tuple((t for t in remaining if t != i)))
            scores.append(((cur ^ i).bit_count() + k, (i,) + order))
        return min(scores)
    return rec(start, tuple(tags))


def chart(m, K, mode):
    words = [sum(((int(v) & 127) << 7 * i for i, v in enumerate(row))) for row in profiles(K)]
    dest = sum(m.words[1:6], [])
    addr = m.words[0]
    work = list(range(size(m) - 3, size(m)))
    gates = []
    estimate = 0

    def positions(mask):
        return [q for i, q in enumerate(addr) if mask >> i & 1]

    def flip(mask):
        gates.extend(((q,) for q in positions(mask)))

    def write(controls, value):
        bits = [q for j, q in enumerate(dest) if value >> j & 1]
        if len(controls) <= 1:
            gates.extend((tuple(controls + [q]) for q in bits))
            return
        chain = []
        src = controls[0]
        for j, c in enumerate(controls[1:]):
            chain.append((src, c, work[j]))
            src = work[j]
        gates.extend(chain)
        gates.extend(((src, q) for q in bits))
        gates.extend(reversed(chain))
    write([], words[0])
    estimate += words[0].bit_count()
    tags = [i for i in range(1, K) if words[i] != words[0]]
    if mode != 'ROUTE':
        raise ValueError(mode)
    inc, route = shortest(tags)
    estimate += inc + sum((6 + (words[t] ^ words[0]).bit_count() for t in tags))
    state = 15
    for t in route:
        flip(state ^ t)
        write(addr, words[t] ^ words[0])
        state = t
    flip(state ^ 15)
    assert estimate == len(gates)
    return (gates, estimate)


@lru_cache(65536)
def lift(old, new, truth):
    if old == new:
        return truth
    positions = [new.index(q) for q in old]
    ans = 0
    for assignment in range(1 << len(new)):
        old_index = sum(((assignment >> j & 1) << k for k, j in enumerate(positions)))
        ans |= (truth >> old_index & 1) << assignment
    return ans


@lru_cache(65536)
def compact(support, table):
    for j in range(len(support) - 1, -1, -1):
        size = 1 << j
        mask = ((1 << (1 << len(support))) - 1) // ((1 << size) + 1)
        if (table ^ table >> size) & mask:
            continue
        tab = 0
        for i in range(1 << len(support) - 1):
            orig = (i >> j << j + 1) + (i & size - 1)
            tab |= (table >> orig & 1) << i
        table = tab
        support = support[:j] + support[j + 1:]
    return (support, table)


def rewrite(src, held, local):
    m = type(src)(src.name, src.widths)
    n = m.nin
    terms = {i: ((i,), 2) for i in range(n)}
    terms[-1] = ((), 0)
    terms[-2] = ((), 1)
    seen = {v: k for k, v in terms.items()}
    remap = list(range(n))
    if held is not None:
        remap[held] = -1

    def arg(i):
        return i if i < 0 else remap[i]

    def neg(ref):
        s, t = ref
        return (s, (1 << (1 << len(s))) - 1 ^ t)
    for op, a, b in src.ops:
        a, b = (arg(a), arg(b))
        if op == 'not':
            form = neg(terms[a])
        else:
            va, ta = terms[a]
            vb, tb = terms[b]
            join = tuple(sorted(set(va) | set(vb)))
            if len(join) <= local:
                av, bv = (lift(va, join, ta), lift(vb, join, tb))
                form = compact(join, av & bv if op == 'and' else av ^ bv)
            else:
                form = None
        if form is not None and form in seen:
            ref = seen[form]
        else:
            inverted = neg(form) if form is not None else None
            if inverted is not None and inverted in seen:
                ref = m.inv(seen[inverted])
            else:
                ref = m.inv(a) if op == 'not' else m.xor(a, b) if op == 'xor' else m.both(a, b)
            if ref not in terms:
                if form is None:
                    form = ((ref,), 2)
                terms[ref] = form
                seen.setdefault(form, ref)
        remap.append(ref)
    m.outputs = [[arg(q) for q in word] for word in src.outputs]
    return m


def circuit(module, phase_parts=False):
    forward = []
    register = [(q, False) for q in range(module.nin)]
    memo = {}
    width = module.nin

    def arg(i):
        return register[i] if i >= 0 else INVERTED_ONE if i == -2 else INVERTED_ZERO

    def complement(ref):
        return (ref[0], not ref[1])

    def combine(op, u, v):
        nonlocal width
        if op == 'xor':
            parity = u[1] ^ v[1]
            if u[0] == v[0]:
                return (-1, parity)
            if u[0] < 0:
                return (v[0], parity)
            if v[0] < 0:
                return (u[0], parity)
            operands = (min(u[0], v[0]), max(u[0], v[0]))
            key = ('xor', operands)
            if key not in memo:
                memo[key] = width
                forward.extend(((q, width) for q in operands))
                width += 1
            return (memo[key], parity)
        assert op == 'and'
        if u == INVERTED_ZERO or v == INVERTED_ZERO:
            return INVERTED_ZERO
        if u == INVERTED_ONE:
            return v
        if v == INVERTED_ONE or u == v:
            return u
        if u[0] == v[0]:
            return INVERTED_ZERO
        u, v = sorted((u, v))
        key = ('and', u, v)
        if key not in memo:
            memo[key] = width
            forward.append((u[0], v[0], width))
            if u[1]:
                forward.append((v[0], width))
            if v[1]:
                forward.append((u[0], width))
            width += 1
        return (memo[key], u[1] and v[1])
    for op, a, b in module.ops:
        register.append(complement(arg(a)) if op == 'not' else combine(op, arg(a), arg(b)))
    if phase_parts:
        assert len(module.outputs) == 1 and len(module.outputs[0]) == 1
        return (forward, width, arg(module.outputs[0][0]))
    copy = []
    offsets = []
    for group in module.outputs:
        assert len(group) == 1
        q, neg = arg(group[0])
        target = width + len(offsets)
        offsets.append(target)
        if q >= 0:
            copy.append((q, target))
        if neg:
            copy.append((target,))
    return (forward + copy + forward[::-1], width + len(offsets), offsets)


def graph(gate_list, outputs):
    index = next((i for i, op in enumerate(gate_list) if op[-1] in outputs))
    prefix = gate_list[:index]
    assert gate_list[-index:] == prefix[::-1]
    operations = defaultdict(list)
    for op in prefix:
        q = op[-1]
        assert all((u < q for u in op[:-1]))
        operations[q].append(op[:-1])
    central = gate_list[index:len(gate_list) - index]
    return (operations, central)


def lower(inputs, operations, outputs, central, slack):
    """Return compute, read, output IDs, total width, and an accounting record.

    A source can be destructively updated iff it is at its last logical use and
    the successor is its XOR with a function independent of that wire. Applying
    the emitted compute gates in reverse subsequently restores its old value.
    """
    order = list(operations)
    needed = {pin for op in central for pin in op[:-1]}
    live = set()
    for q in reversed(order):
        if q in needed:
            live.add(q)
            needed.update((u for term in operations[q] for u in term))
    inner = {u for q in live for term in operations[q] for u in term}
    leaves = live - inner
    read = []
    for op in central:
        if len(op) == 2 and op[0] in leaves:
            read.extend((tuple(term) + (op[-1],) for term in operations[op[0]]))
        else:
            read.append(op)
    last = {}
    for q in order:
        if q in live and q not in leaves:
            for t in operations[q]:
                for u in t:
                    last[u] = q
    for op in read:
        for u in op[:-1]:
            last[u] = -1
    physical = {q: q for q in range(inputs)}
    forward = []
    ready = defaultdict(int)
    width = inputs
    folds = 0

    def end_of(ops):
        local = {}
        for gate in ops:
            tick = max((local.get(x, ready[x]) for x in gate)) + 1
            for x in gate:
                local[x] = tick
        return tick
    for q in order:
        if q not in live or q in leaves:
            continue
        terms = operations[q]
        controls = Counter((u for t in terms for u in t))
        translated = [tuple((physical[u] for u in t)) for t in terms]
        ref = [t + (width,) for t in translated]
        possible = []
        for j, t in enumerate(terms):
            if len(t) != 1:
                continue
            u = t[0]
            if u < inputs or last[u] != q or controls[u] != 1:
                continue
            storage = physical[u]
            candidate = [tt + (storage,) for k, tt in enumerate(translated) if k != j]
            if not candidate:
                continue
            tick = end_of(candidate)
            if slack is None or tick <= end_of(ref) + slack:
                possible.append((tick, storage, candidate))
        if possible:
            _, target, best = min(possible)
            folds += 1
        else:
            target = width
            width += 1
            best = ref
        physical[q] = target
        for op in best:
            assert len(op) == len(set(op))
            now = max((ready[u] for u in op)) + 1
            for u in op:
                ready[u] = now
            forward.append(op)
    physical.update({q: width + i for i, q in enumerate(outputs)})
    new_outputs = [physical[q] for q in outputs]
    copy = [tuple((physical[q] for q in op)) for op in read]
    return (forward, copy, new_outputs, width + len(outputs), dict(folded=folds, dead=len(order) - len(live), directly_deposited=len(leaves)))


def pack(gates):
    role = {}
    end = defaultdict(int)
    barrier = defaultdict(int)
    busy = defaultdict(int)
    buckets = defaultdict(list)
    for g in gates:
        earliest = 0
        blocked = 0
        for j, q in enumerate(g):
            r = j == len(g) - 1
            if role.get(q) != r:
                barrier[q] = end[q]
                role[q] = r
            earliest = max(earliest, barrier[q])
            blocked |= busy[q]
        feasible = ~(blocked >> earliest)
        bit = earliest + (feasible & -feasible).bit_length() - 1
        buckets[bit].append(g)
        for q in g:
            busy[q] |= 1 << bit
            end[q] = max(end[q], bit + 1)
    out = [gate for i in sorted(buckets) for gate in buckets[i]]
    return out


def pack_cost(g, width):
    ticks = [0] * width
    for op in g:
        t = max((ticks[q] for q in op)) + 1
        for q in op:
            ticks[q] = t
    return max(ticks)


descriptors = profiles
build_body = compile_body
loader = chart
source_size = size
specialize = rewrite
initial_circuit = circuit
dependency_graph = graph
depth = pack_cost
