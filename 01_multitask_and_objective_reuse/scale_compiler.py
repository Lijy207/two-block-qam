"""Figure 2 compilers for signed loss differences and the held-out edge (0, m-1)."""
import json
from pathlib import Path

import scale_logic as logic
import shared_targets as engine


SETTINGS = json.loads(Path(__file__).with_name("scale_config.json").read_text(encoding="utf8"))


def lower(raw, mask, col):
    model = engine.specialize(raw, raw.words[mask][col], 4)
    gates, _, outputs = engine.initial_circuit(model)
    operations, copies = engine.dependency_graph(gates, outputs)
    return engine.lower(model.nin, operations, outputs, copies, None)


def schedule(tape, width):
    return min((tape, engine.pack(tape), engine.pack(tape[::-1])[::-1]),
               key=lambda gates: engine.depth(gates, width))


def compile_eight(n, m, rounds, shared):
    """Use the same lowering, scheduling choices and normalization on both routes."""
    front = logic.parity_front(tuple(SETTINGS["parity"])) if shared else None
    raw = logic.make(n, m, rounds, front)
    pre, read, outputs, width, _ = lower(raw, 1, m - 1)
    # Frozen scales (gates, qubits, depth) rank each tape as a whole.
    scales = SETTINGS["normalizers"][f"{n}x{m}_{rounds}"]
    candidates = []
    for extra in (0, 32):
        prefix, w = logic.broadcast_normal(pre, width, extra) if extra else (pre, width)
        gates = schedule(logic.cancel(prefix + read + prefix[::-1], w), w)
        costs = (len(gates), w, engine.depth(gates, w))
        relative = [value / scale for value, scale in zip(costs, scales)]
        candidates.append(((max(relative), sum(relative)), gates, w, outputs))
    _, gates, width, outputs = min(candidates, key=lambda item: item[0])
    return gates, width, outputs


def select_word(model, controls, rows):
    """Apply a little-endian reversible multiplexer to constant or computed words."""
    for flag in controls:
        rows = [[model.xor(a, model.both(flag, model.xor(a, b))) for a, b in zip(x, y)]
                for x, y in zip(rows[::2], rows[1::2])]
    return rows[0]


def compile_catalog(rounds, k):
    """Whole-catalog recompilation at four address bits and seven bits per entry."""
    model = engine.Module("whole", [4, 6] + [3] * 6)
    label, masks = model.words[:2]
    table = engine.profiles(k)
    # Decode the address first, then use each three-bit rating as a selector.
    descriptors = [select_word(model, label, [engine.constant(x, 7) for x in column])
                   for column in zip(*table)]
    padded = descriptors + [[engine.ZERO] * 7] * 3
    deltas = []
    for mask, rating in zip(masks, model.words[2:]):
        word = select_word(model, rating, padded)
        deltas.append([model.both(mask, q) for q in word])
    model.outputs = engine.train_from_differences(model, 2, 3, rounds, deltas, 1)
    prefix, read, outputs, width, _ = lower(model, 1, 2)
    return schedule(prefix + read + prefix[::-1], width), width, outputs
