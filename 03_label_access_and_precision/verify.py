"""Reproduce Fig. 4, Supplementary Methods 6 and Supplementary Fig. 3."""
import argparse
import gzip
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

import label_access
import loss_circuit
import model_bits as bits
import penalty_circuit

HERE = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def qasm(tape, width):
    header = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{width}];']
    for gate in tape:
        op, wires = bits.hw(gate), gate
        header.append(op + " " + ",".join(f"q[{w}]" for w in wires) + ";")
    return ("\n".join(header) + "\n").encode("ascii")


def check_cost(sequence, width, target):
    actual = bits.depth(sequence, width)
    assert all(actual[key] == val for key, val in target.items()), (actual, target)


def loss_check(sequence, width, layout, cases, f, count, addr, targets=None):
    if targets is None:
        targets = list(range(layout.nin, layout.nin+6))
    labels = np.repeat(np.arange(1 << addr), len(cases))
    truth = np.vstack([bits.model(cases, bits.quant_table(bits.statistics(j if j<count else 0, f), f))
                       for j in range(1 << addr)])
    data = np.tile(cases, (1 << addr, 1))
    n = len(labels)
    initial = [0] * width
    bits.set_word(initial,layout.words[0],labels)
    mask = np.zeros(n,int)
    for j,col in enumerate((0,1,None,2,3,4)):
        active = np.zeros(n,bool) if col is None else data[:,col] != 0
        mask |= active.astype(int) << j
        values = np.arange(n)%8 if col is None else np.where(active,data[:,col]-1,(np.arange(n)+j)%8)
        bits.set_word(initial,layout.words[7+j],values)
    bits.set_word(initial,layout.words[6],mask)
    for j in range(6):
        initial[targets[j]] = bits.intbits((labels*np.arange(n)+j*17+9)>>(j%3)&1)
    expected = initial[:]
    for j in range(6):
        expected[targets[j]] ^= bits.intbits(truth[:,j])
    state = initial[:]
    bits.execute(state,sequence,(1<<n)-1)
    assert state == expected
    bits.execute(state,reversed(sequence),(1<<n)-1)
    assert state == initial
    return n


def penalty_check(sequence, mod, cases, f, count, addr):
    data = cases - 3
    labels = np.repeat(np.arange(1 << addr), len(cases))
    n = len(labels)
    targets = [pin for word in mod.out for pin in word]+[mod.bit]
    initial = [0]*mod.peak
    bits.set_word(initial,mod.shared["label"],labels)
    for word,col in zip([w for row in mod.edges for w in row],(2,3,4,0,1,None)):
        vals = np.zeros_like(labels) if col is None else np.tile(data[:,col],1<<addr)
        bits.set_word(initial,word,int(col is not None)+(abs(vals)<<1)+((vals<0).astype(int)<<4))
    rng = np.random.default_rng(181911)
    for pin in targets:
        initial[pin] = bits.intbits(rng.integers(2,size=n,dtype=np.uint8))
    models = [penalty_circuit.reference_grid_sweeps(data,[0,*np.cumsum(penalty_circuit.slopes(j,f))],1<<f)
              for j in range(count)]
    truth = np.vstack([models[j if j<count else 0] for j in range(1<<addr)])
    expected = initial[:]
    for word,col in zip(mod.out,(1,0,2,3,4)):
        vals = truth[:,col]
        for j,pin in enumerate(word):
            bit = vals<0 if j==len(word)-1 else (abs(vals)>>j)&1
            expected[pin] ^= bits.intbits(bit.astype(int))
    expected[mod.bit] ^= bits.intbits((truth[:,0]*truth[:,4]>0).astype(int))
    state = initial[:]
    bits.execute(state,sequence,(1<<n)-1)
    assert state==expected
    bits.execute(state,reversed(sequence),(1<<n)-1)
    assert state==initial
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="run every figure configuration")
    ap.add_argument("--derive", action="store_true",
                    help="also check Fig. 4d output equivalence on the full five-cell domain")
    ap.add_argument("--export", type=Path, help="write circuits as gzipped OpenQASM 2.0")
    ap.add_argument("--part", choices=["ring", "loss", "penalty", "precision", "all"], default="all")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without Python's -O flag so all checks execute.")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)

    def emit(name, gates, width):
        if args.export:
            with (args.export / (name + ".qasm.gz")).open("wb") as f:
                with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
                    stream.write(qasm(gates, width))

    def selected(rows):
        return rows if args.all else rows[:1]

    expect = read_json("expected.json")
    if args.part != "ring":
        archive = np.array(read_json("inputs1032.json"))
    if args.part in ("ring", "all"):
        from fractions import Fraction
        for row in selected(expect["ring"]):
            row = dict(row)
            result = label_access.solve(row["n"], row["family"])
            fixed = Fraction(result.pop("average_fixed"))
            adaptive = Fraction(result["average_optimal"])
            fixed_curve = result.pop("fixed_completion_by_deadline")
            assert abs(float(fixed) - row.pop("fixed_mean")) < 5.01e-7
            if row["n"] == 10:
                ref = row.pop("fixed_curve")
                assert len(ref) == len(fixed_curve)
                assert all(abs(float(Fraction(x))-y) < 5.01e-7 for x,y in zip(fixed_curve,ref))
                print("Supplementary Fig. 3b-e", row["family"],
                      "fixed", fixed_curve, "adaptive", result["optimal_completion_by_deadline"])
            assert result == row
            print(f"Supplementary Fig. 3a n={row['n']} {row['family']} fixed={float(fixed):.6f}"
                  f" adaptive={float(adaptive):.6f} savings={100*float(1-adaptive/fixed):.1f}%"
                  f" one_tree={result['one_tree_optimal_at_all_deadlines']}", flush=True)
    if args.part in ("precision", "all"):
        from precision import verify_precision
        verify_precision(archive)
    if args.part in ("loss", "all"):
        from loss_arithmetic import compile_arithmetic
        samples = [(archive, "archive")]
        if args.derive:
            samples.append((np.array(list(product(range(6),repeat=5))), "all"))
        for row in selected(expect["loss"]):
            f, k, a = (row[z] for z in ("f","k","a"))
            seq, width, layout = loss_circuit.compile_model(f, k, a, row["anchor"])
            check_cost(seq, width, row["cost"])
            assert hashlib.sha256(qasm(seq, width)).hexdigest() == row["qasm_sha256"]
            for cases, key in samples:
                assert loss_check(seq,width,layout,cases,f,k,a) == row["verified"][key]
            emit(f"loss_f{f}_k{k}_local", seq, width)
            counts = [len(seq)]
            for rounds, target in zip((2,4), row["arithmetic_gates"]):
                seq, width, layout, targets = compile_arithmetic(k, a, rounds)
                assert len(seq) == target
                for cases, key in samples:
                    assert loss_check(seq,width,layout,cases,f,k,a,targets) == row["verified"][key]
                emit(f"loss_f{f}_k{k}_arithmetic_t{rounds}", seq, width)
                counts.append(len(seq))
            print("Fig. 4d", k, "local, two rounds, four rounds", counts, flush=True)
    if args.part in ("penalty", "all"):
        for row in selected(expect["penalty"]):
            f, k, a = (row[z] for z in ("f","k","a"))
            raw, mod = penalty_circuit.compile_penalty(f,k,a,reduce=False)
            gates = penalty_circuit.cancel(penalty_circuit.cancel(raw))
            assert len(raw) == row["unreduced_gates"]
            check_cost(gates,mod.peak,row["cost"])
            for name, tape in (("raw",raw), ("reduced",gates)):
                assert penalty_check(tape,mod,archive,f,k,a) == len(archive)*(1<<a)
                emit(f"penalty_f{f}_k{k}_{name}", tape, mod.peak)
            print(f"Fig. 4e f={f} K={k} reduced={len(gates)} unreduced={len(raw)}", flush=True)
        gates, mod = penalty_circuit.compile_penalty(9,16,4,precision_audit=True)
        check_cost(gates,mod.peak,expect["precision9"])
        selector = penalty_circuit.prefix(mod,9,16)
        costs = (2*len(selector),len(mod.body),len(mod.copy),len(mod.body))
        assert costs == (862,41252,73,41252) and sum(costs)==len(gates)
        assert penalty_check(gates,mod,archive,9,16,4) == 16512
        emit("penalty_f9_k16", gates, mod.peak)
        print("Fig. 4f", costs, bits.depth(gates,mod.peak), flush=True)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
