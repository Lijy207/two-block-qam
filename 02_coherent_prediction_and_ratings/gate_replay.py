"""Replay the released loss-family and Q16 fusion gate tapes on bit-packed basis states."""
import gzip
import json
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from integer_inputs import integer_array

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=3)
def tape(name):
    if name not in ("shared_phase", "independent_phase", "rating_fusion"):
        raise ValueError(name)
    with gzip.open(HERE / (name + ".qasm.gz"), "rt", encoding="ascii") as src:
        next(src)
        next(src)
        width = int(re.fullmatch(r"qreg q\[(\d+)\];", next(src).strip())[1])
        gates = []
        for line in src:
            op = line.split()[0]
            pins = tuple(map(int, re.findall(r"q\[(\d+)\]", line)))
            if len(pins) != {"x": 1, "cx": 2, "ccx": 3}[op] or max(pins) >= width:
                raise ValueError("Unexpected gate " + line)
            gates.append(pins)
    return width, gates


def execute(state, gates, lane_mask):
    for pins in gates:
        if len(pins) == 1:
            state[pins[0]] ^= lane_mask
        elif len(pins) == 2:
            state[pins[1]] ^= state[pins[0]]
        else:
            state[pins[2]] ^= state[pins[0]] & state[pins[1]]


def put_word(state, wires, numbers):
    numbers = np.asarray(numbers, dtype="i8")
    for bit, wire in enumerate(wires):
        packed = np.packbits((numbers >> bit) & 1, bitorder="little")
        state[wire] = int.from_bytes(packed.tobytes(), "little")


def get_word(state, wires, n):
    result = np.zeros(n, dtype="i8")
    for bit, wire in enumerate(wires):
        raw = state[wire].to_bytes((n + 7) // 8, "little")
        column = np.unpackbits(np.frombuffer(raw, dtype="u1"), bitorder="little", count=n)
        result += column.astype("i8") << bit
    return result


def fusion_scores(inputs):
    """Evaluate the published clean reversible fusion map on all rows in parallel."""
    values = integer_array(inputs, "Fusion inputs")
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError("Expected first score, second score, correction, weight, k.")
    if np.any((values[:, :2] < 65536) | (values[:, :2] > 327680)) or np.any((values[:, 2] < -262144) | (values[:, 2] > 262144)) or np.any((values[:, 3:] < 0) | (values[:, 3:] > 4)):
        raise ValueError("Outside the rating protocol's signed arithmetic domain.")
    width, gates = tape("rating_fusion")
    state = [0] * width
    edges = (0, 20, 40, 63, 67, 71)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        put_word(state, range(a, b), values[:, i])
    initial = state.copy()
    execute(state, gates, (1 << len(values)) - 1)
    if state[:71] != initial[:71] or any(state[91:]):
        raise ArithmeticError("Fusion circuit left workspace or inputs changed.")
    return get_word(state, range(71, 91), len(values))


def phase_branches(ratings, masks, labels, *, oracle="shared_phase"):
    """Apply U, read the diagonal Z sign, and apply U†; each row is one branch.

    The six columns returned first are the two row factors, three column factors
    and the prediction bit. The second array contains the relative sign applied
    independently to each branch of any superposition over these inputs.
    """
    ratings = integer_array(ratings, "Phase ratings")
    masks = integer_array(masks, "Phase masks")
    labels = integer_array(labels, "Phase labels")
    if ratings.ndim != 2 or ratings.shape[1] != 6 or masks.shape != ratings.shape[:1] or labels.shape != masks.shape:
        raise ValueError("Expected one six-cell row, six-bit mask and three-bit target per branch.")
    n = len(ratings)
    if np.any((ratings < 1) | (ratings > 5)) or np.any((masks < 0) | (masks > 63)) or np.any((labels < 0) | (labels > 7)):
        raise ValueError("Input outside the gate tape's domain.")
    layout = json.loads((HERE / "phase_layout.json").read_text(encoding="utf8"))
    if oracle not in ("shared_phase", "independent_phase"):
        raise ValueError("Unknown Fig. 3 oracle")
    width, gates = tape(oracle)
    assert width == layout["widths"][oracle]
    state = [0] * width
    put_word(state, layout["labels"], labels)
    put_word(state, layout["mask"], masks)
    for j, wires in enumerate(layout["ratings"]):
        put_word(state, wires, ratings[:, j] - 1)
    initial = state.copy()
    execute(state, gates, (1 << n) - 1)
    result = np.column_stack([get_word(state, [w], n) for w in layout["outputs"]])
    expected = initial.copy()
    for w in layout["outputs"]:
        expected[w] = state[w]
    if state != expected:
        raise ArithmeticError("The forward oracle left workspace or inputs changed.")
    signs = 1 - 2 * result[:, -1]
    execute(state, reversed(gates), (1 << n) - 1)
    if state != initial:
        raise ArithmeticError("Inverse did not restore all registers.")
    return result, signs
