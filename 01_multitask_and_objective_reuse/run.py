"""Table 1 and Supplementary Methods 5-6. Multi-task training, prediction and controls."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import multitask


HERE = Path(__file__).resolve().parent
records = json.loads((HERE / 'circuits.json').read_text(encoding='utf8'))
gate_pattern = re.compile(r'q\[(\d+)\]')


def gates(name):
    entry = records[name]
    compressed = (HERE / 'qasm' / name).read_bytes()
    assert hashlib.sha256(compressed).hexdigest() == entry['sha256'], name
    program = gzip.decompress(compressed)
    assert hashlib.sha256(program).hexdigest() == entry['openqasm_sha256'], name
    ops = []
    for line in program.decode('ascii').splitlines():
        if line.startswith(('OPENQASM', 'include', 'qreg', 'qubit', '//')) or not line.strip():
            continue
        cmd = line.split()[0]
        ops.append((cmd, *(int(x) for x in gate_pattern.findall(line))))
    assert len(ops) == entry['gates'], name
    return ops


def play(state, tape, mask):
    for gate in tape:
        if len(gate) == 1:
            val = mask
        elif len(gate) == 2:
            val = state[gate[0]]
        else:
            val = state[gate[0]] & state[gate[1]]
        state[gate[-1]] ^= val


def packed(a):
    return int.from_bytes(np.packbits(a, bitorder='little').tobytes(), 'little')


def train(task, tokens):
    energy = multitask.raw_energy(task, tokens)
    return divmod(multitask.fit_energy(energy, range(2, 9), 2), 9)


def build_slot(rounds, k):
    import shared_targets as targets
    raw = targets.build_body(2, 3, rounds, 1)
    model = targets.specialize(raw, raw.words[6][2], 4)
    original, _, outputs = targets.initial_circuit(model)
    operations, copies = targets.dependency_graph(original, outputs)
    pre, read, outputs, width, _ = targets.lower(model.nin, operations, outputs, copies, None)
    loader, _ = targets.loader(raw, k, 'ROUTE')
    split = targets.source_size(raw) - 3
    loader = [tuple(width + q - split if q >= split else q for q in gate) for gate in loader]
    tape = loader + pre + read + pre[::-1] + loader[::-1]
    return min((tape, targets.pack(tape), targets.pack(tape[::-1])[::-1]), key=lambda z: targets.depth(z, width + 3))


def verify_training():
    """Compile both blocks and replay all admissible inputs, including all four queries."""
    inputs = np.arange(65536)
    truth = np.empty(len(inputs), dtype=np.int32)
    for task in range(4):
        for raw in range(4096):
            tokens = [(raw >> (3*i)) & 7 for i in range(4)]
            energy = multitask.raw_energy(task, tokens)
            a, b = train(task, tokens)
            # Flat C-order argmin is the lexicographically first of all 81 candidate pairs.
            assert 9*a+b == int(energy.argmin()), (task, tokens)
            for query in range(4):
                prediction = multitask.predict_bits(task, query, a, b)
                truth[raw + (task << 12) + (query << 14)] = a + (b << 4) + ((prediction & 31) << 8)

    support = json.loads((HERE / "training_support.json").read_text(encoding="utf8"))
    width, stream, _ = multitask.compile_training(support, range(2, 9), sweeps=2)
    name = "explicit.qasm.gz"
    explicit = gates(name)
    assert width == records[name]["width"]
    assert len(explicit) == sum(1 for _ in stream())
    assert all((cmd, *ports) == target for (cmd, ports), target in zip(stream(), explicit))
    full = (1 << len(inputs)) - 1
    outputs = range(16, 29)
    state = [packed((inputs >> k) & 1) for k in range(16)] + [0] * (width-16)
    for j, q in enumerate(outputs):
        state[q] = packed(((inputs * (j+3) + 17*j) >> (j%6)) & 1)
    initial = state.copy()
    tape = [entry[1:] for entry in explicit]
    play(state, tape, full)
    expected = initial.copy()
    words = np.zeros(len(inputs), dtype=np.int32)
    for j, q in enumerate(outputs):
        expected[q] ^= packed((truth >> j) & 1)
        bits = (state[q] ^ initial[q]).to_bytes(len(inputs)//8, "little")
        column = np.unpackbits(np.frombuffer(bits, dtype="u1"), bitorder="little")
        words |= column.astype(np.int32) << j
    assert state == expected
    play(state, reversed(tape), full)
    assert state == initial

    # Score decoded predictions from the reversible replay, not saved model indices.
    cases = json.loads(gzip.decompress((HERE / "panel_inputs.json.gz").read_bytes()))
    panels = {}
    for case in cases:
        task = case["task"]
        offset = (task << 12) + sum(x << (3*i) for i, x in enumerate(case["train"]))
        query_words = words[offset + (np.asarray(case["probes"]) << 14)]
        indices = 9 * (query_words & 15) + ((query_words >> 4) & 15)
        assert np.all(indices == case["model_index"])
        predictions = query_words >> 8
        predictions = np.where(predictions >= 16, predictions - 32, predictions)
        actual = np.asarray(case["truth"])
        if task == 1:
            metric = float(np.mean(predictions == actual))
        elif task == 2:
            metric = float(multitask.adjusted_rand_index(actual.tolist(), predictions.tolist()))
        else:
            metric = float(np.mean((predictions / 2 - actual)**2))
        assert abs(metric-case["quality"]) < 1e-12, case
        panels.setdefault(case["panel"], [[] for _ in range(4)])[task].append(metric)
    assert len(cases) == 272
    return dict(panel_cases=len(cases), model_inputs=4*4096,
                model_and_query_cases=len(inputs), workspace_clean=True,
                panel_metrics_by_task={k: [float(np.mean(v)) for v in tasks]
                                       for k, tasks in panels.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--controls", action="store_true", help="include the six paper controls")
    cli.add_argument("--csv", type=Path, help="write expanded-panel Table 1, including controls")
    args = cli.parse_args()
    report = verify_training()
    print(json.dumps(report, indent=2), flush=True)
    if not (args.controls or args.csv):
        return
    import csv
    from decimal import Decimal, ROUND_HALF_UP
    import table1_controls as controls

    with gzip.open(HERE / "panel_inputs.json.gz", "rt", encoding="utf-8") as handle:
        rows = controls.evaluate(json.load(handle))
    expected = json.loads((HERE / "table1_controls_reference.json").read_text(encoding="utf-8"))
    for row in rows:
        target = expected[row["panel"]][row["task"]][row["method"]]
        assert abs(row["mean"] - target) <= 1e-12, row
        if row["method"] in ("Direct", "Alt."):
            ours = report["panel_metrics_by_task"][row["panel"]][controls.TASKS.index(row["task"])]
            assert abs(row["mean"] - ours) <= 1e-12, row
    header = ["task", "metric", *controls.STOCHASTIC, "Alt.", "Direct", "Ours"]
    table = []
    for task, name in enumerate(controls.TASKS):
        data = {row["method"]: row["mean"] for row in rows
                if row["panel"] == "expanded" and row["task"] == name}
        data["Ours"] = report["panel_metrics_by_task"]["expanded"][task]
        # Round only for display. Use full precision for comparisons.
        table.append([name, controls.METRICS[task], *[
            str(Decimal(str(data[k])).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
            for k in header[2:]]])
    for row in [header, *table]:
        print(",".join(row))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header, *table])


if __name__ == "__main__":
    main()
