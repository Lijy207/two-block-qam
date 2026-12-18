"""Finite objectives, two-block updates and reversible synthesis for Table 1."""

from collections import Counter as ext_collections_Counter
from functools import lru_cache as ext_functools_lru_cache
from numpy import arange as ext_numpy_arange
from numpy import argmin as ext_numpy_argmin
from operator import index
from numpy import einsum as ext_numpy_einsum
from numpy import maximum as ext_numpy_maximum
from numpy import minimum as ext_numpy_minimum
from numpy import where as ext_numpy_where
import numpy as ext_numpy


const_run_experiment_FACTORS = ext_numpy.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]])
const_baseline_ZERO = -1
const_baseline_ONE = -2
const_grid_circuit_ONE = -2
const_grid_circuit_ZERO = -1
const_shared_solver_SCORE_BITS = 10
const_circuits_ONE = -2
const_circuits_ZERO = -1


def raw_energy(task, tokens):
    tokens = ext_numpy.asarray(tokens)
    if tokens.dtype.kind not in 'biu' or ext_numpy.any(tokens < 0) or ext_numpy.any(tokens > 7):
        raise ValueError("Expected integer observation codes from 0 to 7.")
    tokens = tokens.astype(ext_numpy.int64, copy=False)
    x, y = (tokens >> 2, (tokens & 3) - 1)
    x, y = (x[:, None, None], y[:, None, None])
    a = (ext_numpy_arange(9)[None, :, None] - 4) / 2
    b = (ext_numpy_arange(9)[None, None, :] - 4) / 2
    if task == 0:
        return (32 * (((a * x + b - y) ** 2).mean(0) / 2 + abs(a[0]) / 8)).astype(int)
    if task == 1:
        return (32 * (ext_numpy_maximum(0, 1 - ext_numpy_where(y > 0, 1, -1) * (a * x + b)).mean(0) + a[0] ** 2 / 8)).astype(int)
    if task == 2:
        return (32 * ext_numpy_minimum((y - a) ** 2, (y - b) ** 2).mean(0)).astype(int)
    matrices = ext_numpy_einsum('ai,bj->ijab', const_run_experiment_FACTORS, const_run_experiment_FACTORS).reshape(4, 9, 9)
    return (16 * ((matrices - y) ** 2).sum(0)).astype(int)


def fit_energy(E, seeds, sweeps):
    ends = []
    for seed in seeds:
        b = seed
        for _ in range(sweeps):
            a = int(ext_numpy_argmin(E[:, b]))
            b = int(ext_numpy_argmin(E[a]))
        ends.append((int(E[a, b]), 9 * a + b))
    return min(ends)[1]


def vector(i):
    i = index(i)
    return (i // 3 - 1, i % 3 - 1)


def decoder(task, probe, a, b):
    probe, a, b = index(probe), index(a), index(b)
    m, c = (a - 4, b - 4)
    if task == 0:
        return m * (probe & 1) + c
    if task == 1:
        return int(m * (probe & 1) + c > 0)
    if task == 2:
        left, right = sorted((m, c))
        point = 2 * (probe - 1)
        return int(abs(point - right) < abs(point - left))
    return 2 * vector(a)[probe // 2] * vector(b)[probe % 2]


def ari(true, pred):

    def pairs(hist):
        return sum((v * (v - 1) // 2 for v in hist.values()))
    n = len(true)
    allpairs = n * (n - 1) // 2
    joint = pairs(ext_collections_Counter(zip(true, pred)))
    m1, m2 = (pairs(ext_collections_Counter(true)), pairs(ext_collections_Counter(pred)))
    expect = m1 * m2 / allpairs
    top = (m1 + m2) / 2 - expect
    return (joint - expect) / top if top else 1.0


class Boolean:

    def __init__(self, record=False):
        self.wires = 0
        self.counts = ext_collections_Counter()
        self.tape = [] if record else None
        self.layers = []

    def alloc(self):
        wire = self.wires
        self.wires += 1
        self.layers.append(0)
        return wire

    def gate(self, name, *wires):
        self.counts[name] += 1
        layer = max((self.layers[q] for q in wires)) + 1
        for q in wires:
            self.layers[q] = layer
        if self.tape is not None:
            self.tape.append((name, wires))

    def inv(self, a):
        if a < 0:
            return const_baseline_ONE if a == const_baseline_ZERO else const_baseline_ZERO
        t = self.alloc()
        self.gate('cx', a, t)
        self.gate('x', t)
        return t

    def xor(self, a, b):
        if a == const_baseline_ZERO or a == b:
            return b if a == const_baseline_ZERO else const_baseline_ZERO
        if b == const_baseline_ZERO:
            return a
        if a == const_baseline_ONE or b == const_baseline_ONE:
            return self.inv(b if a == const_baseline_ONE else a)
        t = self.alloc()
        self.gate('cx', a, t)
        self.gate('cx', b, t)
        return t

    def both(self, a, b):
        if a == const_baseline_ZERO or b == const_baseline_ZERO:
            return const_baseline_ZERO
        if a == const_baseline_ONE or a == b:
            return b
        if b == const_baseline_ONE:
            return a
        t = self.alloc()
        self.gate('ccx', a, b, t)
        return t

    def choose(self, control, yes, no):
        return self.xor(no, self.both(control, self.xor(yes, no)))

    def add(self, a, b, carry=const_baseline_ZERO, want_carry=False):
        ans = []
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            p = self.xor(x, y)
            ans.append(self.xor(p, carry))
            if want_carry or i < len(a) - 1:
                carry = self.xor(self.both(x, y), self.both(p, carry))
        return (ans, carry) if want_carry else ans

    def sub(self, a, b, want_carry=False):
        return self.add(a, [self.inv(x) for x in b], const_baseline_ONE, want_carry)


def alloc(c, n):
    return [c.alloc() for _ in range(n)]


def bits(v, n):
    return [const_grid_circuit_ONE if v >> i & 1 else const_grid_circuit_ZERO for i in range(n)]


def lookup(c, addr, values, n):

    @ext_functools_lru_cache(None)
    def mux(s, a, b):
        return c.choose(s, a, b)
    words = [bits(t, n) for t in values]
    for s in addr:
        words = [[mux(s, b, a) for a, b in zip(words[i], words[i + 1])] for i in range(0, len(words), 2)]
    assert len(words) == 1
    return words[0]


def penalty_cost(task, a):
    a = index(a)
    return (2 * abs(a - 4), (a - 4) ** 2, 0, 0)[task]


def observation_cost(task, row, token, a, b):
    token, a, b = index(token), index(a), index(b)
    x, y = (token >> 2, (token & 3) - 1)
    m, c = (a - 4, b - 4)
    if task == 0:
        return (2 * y - m * x - c) ** 2
    if task == 1:
        label = 1 if y > 0 else -1
        return 4 * max(0, 2 - label * (m * x + c))
    if task == 2:
        return 2 * min((2 * y - m) ** 2, (2 * y - c) ** 2)
    return 16 * (y - vector(a)[row // 2] * vector(b)[row % 2]) ** 2


@ext_functools_lru_cache(None)
def candidate_score(a, b):
    c = Boolean(True)
    rows = [alloc(c, 3) for _ in range(4)]
    task = alloc(c, 2)
    value = lookup(c, task, [penalty_cost(t, a) for t in range(4)], const_shared_solver_SCORE_BITS)
    for j, row in enumerate(rows):
        values = [observation_cost(k >> 3, j, k & 7, a, b) for k in range(32)]
        value = c.add(value, lookup(c, row + task, values, const_shared_solver_SCORE_BITS))
    return (c, value)


@ext_functools_lru_cache(None)
def choose_index(indices, include_value):
    c = Boolean(True)
    words = [alloc(c, 10) for _ in indices]
    val = words[0]
    idx = bits(indices[0], 4)
    for current, word in zip(indices[1:], words[1:]):
        _, keep = c.sub(word, val, want_carry=True)
        idx = [c.choose(keep, x, y) for x, y in zip(idx, bits(current, 4))]
        val = [c.choose(keep, x, y) for x, y in zip(val, word)]
    return (c, idx + (val if include_value else []))


@ext_functools_lru_cache(None)
def read_nine(nbits):
    c = Boolean(True)
    rows = [alloc(c, nbits) for _ in range(9)]
    address = alloc(c, 4)
    rows += [rows[-1]] * 7
    for bit in address:
        rows = [[c.choose(bit, y, x) for x, y in zip(rows[i], rows[i + 1])] for i in range(0, len(rows), 2)]
    return (c, rows[0])


def minword(c, words):
    """Stable unsigned minimum, including its index."""
    best = words[0]
    index = bits(0, (len(words) - 1).bit_length())
    for j, word in enumerate(words[1:], 1):
        _, keep = c.sub(word, best, want_carry=True)
        best = [c.choose(keep, x, y) for x, y in zip(best, word)]
        index = [c.choose(keep, x, y) for x, y in zip(index, bits(j, len(index)))]
    return (best, index)


@ext_functools_lru_cache(None)
def choose_model(n):
    c = Boolean(True)
    words = [alloc(c, 18) for _ in range(n)]
    key, _ = minword(c, words)
    return (c, key[4:8] + key[:4])


def output_word():
    c = Boolean(True)
    controls = alloc(c, 12)
    values = [decoder(k >> 10, k >> 8 & 3, min(k & 15, 8), min(k >> 4 & 15, 8)) for k in range(4096)]
    return (c, lookup(c, controls, values, 5))


def macro_gates(macro, src, dst, scratch):
    c, answer = macro
    wires = src + list(range(scratch, scratch + c.wires - len(src)))

    def mapped(tape):
        for op, qs in tape:
            yield (op, tuple((wires[q] for q in qs)))
    yield from mapped(c.tape)
    for w, q in zip(answer, dst):
        if w == const_circuits_ONE:
            yield ('x', (q,))
        elif w != const_circuits_ZERO:
            yield ('cx', (wires[w], q))
    yield from mapped(reversed(c.tape))


def circuit(supports, seeds, sweeps=2):
    cursor = 29
    stages = []

    def allocate(n):
        nonlocal cursor
        cursor += n
        return list(range(cursor - n, cursor))

    def unit(macro, src):
        dest = allocate(len(macro[1]))
        stages.append((macro, src, dest))
        return dest
    pairs = {(a, b) for a, row in enumerate(supports['rows']) for b in row}
    pairs |= {(a, b) for b, col in enumerate(supports['cols']) for a in col}
    score = {(a, b): unit(candidate_score(a, b), list(range(14))) for a, b in sorted(pairs)}
    cs = {}
    rs = {}
    for a, bs in enumerate(supports['rows']):
        rs[a] = unit(choose_index(tuple(bs), True), sum([score[a, b] for b in bs], []))
    for b, aa in enumerate(supports['cols']):
        cs[b] = unit(choose_index(tuple(aa), False), sum([score[a, b] for a in aa], []))
    ends = []
    for seed in seeds:
        A = cs[seed]
        for step in range(sweeps):
            B = unit(read_nine(4), sum([rs[i][:4] for i in range(9)], []) + A)
            if step + 1 < sweeps:
                A = unit(read_nine(4), sum([cs[i] for i in range(9)], []) + B)
        value = unit(read_nine(10), sum([rs[i][4:] for i in range(9)], []) + A)
        ends.extend(B + A + value)
    word = unit(choose_model(len(seeds)), ends)
    A, B = (word[:4], word[4:])
    query = (output_word(), A + B + [14, 15, 12, 13], list(range(24, 29)))
    width = cursor + max((t.wires - len(src) for (t, _), src, _ in stages + [query]))

    def gates():
        for s in stages:
            yield from macro_gates(*s, cursor)
        for src, dst in zip(A + B, range(16, 24)):
            yield ('cx', (src, dst))
        yield from macro_gates(*query, cursor)
        for s in reversed(stages):
            yield from macro_gates(*s, cursor)
    return (width, gates, len(pairs))


predict_bits = decoder
adjusted_rand_index = ari
compile_training = circuit
