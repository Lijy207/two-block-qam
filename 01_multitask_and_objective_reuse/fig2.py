"""Rebuild and check Figure 2a-f on a CPU, including both comparison circuits."""
from itertools import product
import json

import numpy as np

from run import build_slot, gates, packed, play, records
from scale_compiler import compile_catalog, compile_eight
import shared_targets as engine


# Paper values, used only as assertions on measurements after recompilation.
# Rows contain shared and independent triples (native gates, qubits, depth).
EXPECTED = {
    (2, 3, 1): ((1378, 404, 133), (4048, 1033, 198)),
    (2, 3, 4): ((3412, 995, 474), (15100, 4081, 816)),
    (4, 4, 1): ((4684, 1346, 175), (17672, 4762, 272)),
    (4, 4, 4): ((12922, 3782, 643), (70494, 19638, 1154)),
    (8, 8, 1): ((22186, 6358, 280), (101868, 28350, 394)),
    (8, 8, 4): ((66118, 19366, 1116), (405502, 115382, 1739)),
}
# Fixed-slot and whole-catalog costs, followed by the fixed-slot load + unload.
TOTALS = {(1, 8): (1832, 1544, 220), (1, 9): (1868, 1834, 256),
          (4, 8): (4430, 3542, 220), (4, 9): (4466, 4420, 256)}


def check_tape(name, tape):
    assert [tuple(g[1:]) for g in gates(name)] == tape, name


def replay(tape, width, outputs, inputs, truth, dirty, size):
    """Verify XOR delivery to occupied outputs and compare every workspace wire."""
    state = [0] * width
    for pin, value in inputs:
        state[pin] = value
    for q, value in zip(outputs, dirty, strict=True):
        state[q] = value
    start = state.copy()
    expected = state.copy()
    for q, bits in zip(outputs, truth, strict=True):
        expected[q] ^= bits
    mask = (1 << size) - 1
    play(state, tape, mask)
    assert state == expected
    play(state, reversed(tape), mask)
    assert state == start


def encoded(ratings, capacity):
    """Bit planes for all objective addresses, then for the six or more cells."""
    n = len(ratings)
    labels = np.repeat(np.arange(capacity), n)
    address = [packed((labels >> j) & 1) for j in range((capacity - 1).bit_length())]
    values = [packed(np.tile(((z - 1) >> j) & 1, capacity))
              for z in ratings.reshape(n, -1).T for j in range(3)]
    return address, values


def scaling():
    rng = np.random.default_rng(20261202)
    results = []
    for (n, m, rounds), costs in EXPECTED.items():
        # Paired functional checks, in addition to the structural resource counts.
        examples = 64
        size = 8 * examples
        ratings = rng.integers(1, 6, (examples, n, m))
        masks = rng.random((examples, n, m)) < .65
        masks[:, 0, -1] = False
        addr, values = encoded(ratings, 8)
        flags = [packed(np.tile(z, 8)) for z in masks.reshape(examples, -1).T]
        inputs = list(enumerate(addr + flags + values))
        reference = [engine.reference(ratings, masks, k, rounds) for k in range(8)]
        truth = [packed(col) for col in np.vstack(reference).T]
        dirty = [packed(rng.integers(0, 2, size, dtype=np.uint8)) for _ in truth]
        row = dict(shape=[n, m], rounds=rounds)
        for strategy, expected in zip(("shared", "independent"), costs):
            shared = strategy == "shared"
            tape, width, outputs = compile_eight(n, m, rounds, shared)
            if shared:
                name = f"compiled_parity_{n}x{m}_{rounds}.qasm.gz"
                check_tape(name, tape)
                assert records[name]["width"] == width and records[name]["output_ids"] == outputs
            replay(tape, width, outputs, inputs, truth, dirty, size)
            depth = engine.depth(tape, width)
            assert (len(tape), width, depth) == expected, (row, strategy)
            row[strategy] = dict(gates=len(tape), qubits=width, depth=depth)
        results.append(row)
    return results


def extension():
    # Four objective bits. Addresses outside the catalog map to loss zero.
    circuits = []
    results = []
    for rounds in (1, 4):
        raw = engine.build_body(2, 3, rounds, 1)
        for k in (8, 9):
            name = f"slots_{k}_{rounds}.qasm.gz"
            fixed = build_slot(rounds, k)
            rec = records[name]
            check_tape(name, fixed)
            load_unload = 2 * len(engine.loader(raw, k, "ROUTE")[0])
            whole, width, outputs = compile_catalog(rounds, k)
            assert (len(fixed), len(whole), load_unload) == TOTALS[rounds, k]
            results.append(dict(rounds=rounds, objectives=k, fixed_slot=len(fixed),
                                whole_catalog=len(whole), load_unload=load_unload,
                                body_output_cleanup=len(fixed) - load_unload))
            # First four wires encode the address. In the fixed-slot layout,
            # the five 7-bit descriptor registers precede the observation mask.
            circuits.append((rounds, k, rec["words"][rec["maskword"]][0],
                             fixed, rec["width"], rec["outputs"]))
            circuits.append((rounds, k, 4, whole, width, outputs))
    increments = []
    for first, last in zip(results[::2], results[1::2]):
        assert first["body_output_cleanup"] == last["body_output_cleanup"]
        increments.append(dict(rounds=first["rounds"],
                               fixed_slot=last["fixed_slot"] - first["fixed_slot"],
                               whole_catalog=last["whole_catalog"] - first["whole_catalog"]))

    # Enumerate 32 masks x 5^5 rating assignments. The upper-right query
    # stays hidden. Its filler varies across the batch but never enters fitting.
    field = np.array(list(product(range(1, 6), repeat=5)))
    ratings = np.empty((len(field), 6), dtype=int)
    ratings[:, [0, 1, 3, 4, 5]] = field
    ratings[:, 2] = np.arange(len(field)) % 5 + 1
    ratings = ratings.reshape(-1, 2, 3)
    addr, values = encoded(ratings, 16)
    size = 16 * len(ratings)
    dirty = [packed(((np.arange(size) * (11 + j) + 37) >> (j % 5)) & 1) for j in range(6)]
    changed = {1: 0, 4: 0}
    tested = 0
    for mask in range(64):
        if mask & 4:
            continue
        flags = np.array([(mask >> i) & 1 for i in range(6)])
        masks = np.broadcast_to(flags.reshape(1, 2, 3), ratings.shape)
        data = [(1 << size) - 1 if flag else 0 for flag in flags] + values
        tested += len(ratings)
        truth = {}
        for rounds in (1, 4):
            ref = [engine.reference(ratings, masks, tag, rounds) for tag in range(9)]
            changed[rounds] += int(np.sum(ref[8][:, -1] != ref[0][:, -1]))
            for k in (8, 9):
                full = np.vstack([ref[tag if tag < k else 0] for tag in range(16)])
                truth[rounds, k] = [packed(col) for col in full.T]
        for rounds, k, offset, tape, width, outputs in circuits:
            inputs = list(enumerate(addr)) + list(enumerate(data, offset))
            replay(tape, width, outputs, inputs, truth[rounds, k], dirty, size)
    assert tested == 100000 and changed == {1: 1568, 4: 1448}
    return dict(totals=results, additional_gates=increments, inputs=tested,
                predictions_different_from_default=changed)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    print(json.dumps({"Fig. 2a-c": scaling(), "Fig. 2d-f": extension()}, indent=2))
