"""Build shared and independently dispatched eight-loss training graphs."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from random import Random

import numpy as np

from shared_targets import BITS, ONE, ZERO, Module, model_loss as loss, train_from_differences


class Common(Module):

    def __init__(self, widths):
        super().__init__('pooled', widths)
        self.pool = {}

    def node(self, op, a, b=0):
        if op != 'not' and a > b:
            a, b = (b, a)
        if op == 'not' and a >= self.nin:
            old, source, _ = self.ops[a - self.nin]
            if old == 'not':
                return source
        key = (op, a, b)
        if key not in self.pool:
            self.pool[key] = super().node(*key)
        return self.pool[key]


def indicator(m, word, k):
    out = ONE
    for i, v in enumerate(word):
        out = m.both(out, v if k >> i & 1 else m.inv(v))
    return out


def code(bits):
    return [int(v) >> k & 1 for v in bits for k in range(BITS)]


def program(m):
    r = np.arange(1, 6)
    return (loss(m, r - 2) - loss(m, r - 4)).astype(np.int64)


def dead_code_elimination(m):
    used = {q for w in m.outputs for q in w if q >= m.nin}
    for i in reversed(range(len(m.ops))):
        if m.nin + i in used:
            op, a, b = m.ops[i]
            if a >= m.nin:
                used.add(a)
            if op != 'not' and b >= m.nin:
                used.add(b)
    smaller = Module('live', m.widths)
    trans = {i: i for i in range(-2, m.nin)}
    for i, (op, a, b) in enumerate(m.ops, m.nin):
        if i in used:
            trans[i] = smaller.node(op, trans[a], 0 if op == 'not' else trans[b])
    smaller.outputs = [[trans[x] for x in w] for w in m.outputs]
    return smaller


def make(nr, nc, rounds, truth_bit):
    """A shared descriptor decoder or one branch per objective on the same inputs."""
    ne = nr * nc
    m = Common([3, ne] + [3] * ne)
    labels = [indicator(m, m.words[0], i) for i in range(8)]
    descriptors = [code(program(i)) for i in range(8)]
    data_flags = [[m.both(mask, indicator(m, r, k)) for k in range(5)] for mask, r in zip(m.words[1], m.words[2:])]

    def cell_terms(desc):
        out = []
        for flags in data_flags:
            word = []
            for j in range(BITS):
                total = ZERO
                for k, flag in enumerate(flags):
                    total = m.xor(total, m.both(flag, desc[k * BITS + j]))
                word.append(total)
            out.append(word)
        return out
    if truth_bit is not None:
        desc = [truth_bit(m, bits, labels) for bits in zip(*descriptors)]
        m.outputs = train_from_differences(m, nr, nc, rounds, cell_terms(desc))
    else:
        # Train eight constant-descriptor branches. Multiplex the output bits.
        separate = []
        for row in descriptors:
            desc = [ONE if bit else ZERO for bit in row]
            separate.append(train_from_differences(m, nr, nc, rounds, cell_terms(desc)))
        for bits in zip(*separate):
            base = bits[0][0]
            value = base
            for label, bit in zip(labels[1:], bits[1:]):
                value = m.xor(value, m.both(label, m.xor(bit[0], base)))
            m.outputs.append([value])
    return dead_code_elimination(m)


@lru_cache(None)
def parity_program(polarity, rule, seed):
    rng = Random(seed)
    equations = {}
    coeff = {}
    # Each of the 30 descriptor bits is a Boolean function of a 3-bit address.
    columns = zip(*(code(program(i)) for i in range(8)))
    for col in sorted({sum(x << j for j, x in enumerate(bits)) for bits in columns}):
        term = [col >> (i ^ polarity) & 1 for i in range(8)]
        for j in range(3):
            for i in range(8):
                if i >> j & 1:
                    term[i] ^= term[i ^ 1 << j]
        equations[col] = {k for k in range(1, 8) if term[k]}
        coeff[col] = term[0]
    dag = {}
    rem = list({frozenset(eq) for eq in equations.values()})
    rem = list(sorted(rem, key=lambda eq: tuple(sorted(eq))))
    nextid = 8
    dep = {j: 0 if j.bit_count() == 1 else 1 if j.bit_count() == 2 else 2 for j in range(1, 8)}
    while True:
        counts = Counter((pair for eq in rem for pair in combinations(sorted(eq), 2)))
        if not counts:
            break
        freq = max(counts.values())
        if freq < 2:
            break
        ties = [pair for pair, count in counts.items() if count == freq]

        def key(p):
            x, y = p
            return (max(dep[x], dep[y]) if rule < 2 else 0, abs(dep[x] - dep[y]) if rule % 2 == 0 else 0, rng.random())
        x, y = min(ties, key=key)
        dag[nextid] = (x, y)
        dep[nextid] = 1 + max(dep[x], dep[y])

        def replace(eq):
            if x in eq and y in eq:
                return eq - {x, y} | {nextid}
            return eq
        rem = [replace(eq) for eq in rem]
        equations = {col: replace(eq) for col, eq in equations.items()}
        nextid += 1
    for col, eq in equations.items():
        seq = sorted(eq)
        while len(seq) > 1:
            seq.sort(key=lambda z: (dep[z], z))
            x = seq.pop(0)
            y = seq.pop(0)
            existing = next((k for k, p in dag.items() if set(p) == {x, y}), None)
            if existing is None:
                existing = nextid
                dag[existing] = (x, y)
                dep[existing] = 1 + max(dep[x], dep[y])
                nextid += 1
            seq.append(existing)
        equations[col] = seq[0] if seq else 0
    return (dag, equations, coeff)


def parity_front(conf):
    polarity, rule, seed = conf
    dag, out, sign = parity_program(*conf)
    intern = {}

    def load(m, bits, flags):
        if not intern:
            intern[0] = ZERO
            for j, wire in enumerate(m.words[0]):
                intern[1 << j] = m.inv(wire) if polarity >> j & 1 else wire

        def emit(k):
            if k not in intern:
                if k <= 7:
                    sub = k & -k
                    intern[k] = m.both(emit(sub), emit(k ^ sub))
                else:
                    x, y = dag[k]
                    intern[k] = m.xor(emit(x), emit(y))
            return intern[k]
        c = sum((x << j for j, x in enumerate(bits)))
        val = emit(out[c])
        return m.inv(val) if sign[c] else val
    return load


def broadcast_normal(pre, width, budget):
    last = {q: i for i, op in enumerate(pre) for q in op[-1:]}
    freq = Counter((q for i, op in enumerate(pre) for q in op[:-1] if i > last.get(q, -1)))
    duplicate = {}
    for _ in range(budget):
        q = max(freq, key=lambda q: freq[q] / (1 + duplicate.get(q, 0)))
        if freq[q] / (1 + duplicate.get(q, 0)) <= 4:
            break
        duplicate[q] = duplicate.get(q, 0) + 1
    nextq = width
    lanes = {}
    insert = defaultdict(list)
    for q, count in duplicate.items():
        slots = [q, *range(nextq, nextq + count)]
        nextq += count
        lanes[q] = slots
        for j in range(1, len(slots)):
            insert[last.get(q, -1)].append((slots[(j - 1) // 2], slots[j]))
    new = list(insert[-1])
    offset = Counter()
    for i, op in enumerate(pre):
        controls = []
        for q in op[:-1]:
            if q in lanes and i > last.get(q, -1):
                slots = lanes[q]
                point = (offset[q] // max(1, (freq[q] + len(slots) - 1) // len(slots))) % len(slots)
                controls.append(slots[point])
                offset[q] += 1
            else:
                controls.append(q)
        new.append(tuple(controls) + (op[-1],))
        new.extend(insert[i])
    return (new, nextq)


def cancel(gates, width):
    previous_length = -1
    while previous_length != len(gates):
        previous_length = len(gates)
        reads = [-1] * width
        writes = [-1] * width
        pending = {}
        drops = set()
        for i, g in enumerate(gates):
            op = tuple(sorted(g[:-1])) + (g[-1],)
            conflict = max([reads[g[-1]]] + [writes[q] for q in g[:-1]])
            if op in pending and pending[op] > conflict:
                drops.update([i, pending.pop(op)])
            else:
                pending[op] = i
            for q in g[:-1]:
                reads[q] = i
            writes[g[-1]] = i
        gates = [op for i, op in enumerate(gates) if i not in drops]
    return gates
