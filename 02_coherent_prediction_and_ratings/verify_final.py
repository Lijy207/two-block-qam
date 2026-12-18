"""Verify Figure 3 and the 900 Q16 fusion boundary inputs in Supplementary Methods 5."""
import argparse
import math
from collections import Counter
from fractions import Fraction
from itertools import product
import hashlib
import json
from pathlib import Path

import ratings
import numpy as np
from gate_replay import execute, get_word, phase_branches, put_word, tape

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()


def check_phase(report):
    """Figure 3. Replay both oracles and evaluate the two interference examples."""
    with np.load(INPUTS / "phase_inputs.npz", allow_pickle=False) as inputs:
        cases, masks = inputs["rating"], inputs["mask"]
    labels = np.tile(np.arange(8), len(cases))
    assert len(labels) == report["phase"]["basis_branches"] == 8256
    shared = None
    for name in ("shared_phase", "independent_phase"):
        output, signs = phase_branches(np.repeat(cases, 8, axis=0), np.repeat(masks, 8),
                                       labels, oracle=name)
        assert digest(output) == report["phase"]["outputs_sha256"]
        assert np.array_equal(signs, 1 - 2 * output[:, -1])
        if shared is None:
            shared = output
        else:
            np.testing.assert_array_equal(output, shared)
        width, gates = tape(name)
        # Earliest available logical layer, with dependencies on all operands.
        levels = [0] * width
        for gate in gates:
            layer = 1 + max(levels[q] for q in gate)
            for q in gate:
                levels[q] = layer
        actual = dict(gates=len(gates), depth=max(levels), qubits=width)
        assert actual == report["phase_resources"][name], (name, actual)
        print(f"Fig. 3c {name}: {actual}, {len(labels)} forward and inverse checks.")
        for obs in report["published_phase_examples"]:
            ix = 8 * obs["input_row"] + np.asarray(obs["labels"])
            branches = output[ix]
            relative_sign = int(signs[ix[0]] * signs[ix[1]])
            target_sign = (-1) ** obs["expected_relative_phase_pi"]
            assert relative_sign == target_sign
            mode = obs["ablation"]
            # Without inversion, the six output wires retain the branch record.
            if mode == "skip_inverse":
                clean = (~np.any(branches, axis=1)).astype(int)
                visible = int(np.array_equal(branches[0], branches[1]))
            else:
                clean = np.ones(2, dtype=int)
                visible = int(mode == "clean")
            fidelity = clean.sum()/4 if mode == "dephased" else (clean.sum()/2)**2
            error = (0.0 if relative_sign == target_sign else math.pi) if visible else None
            measured = (float(fidelity), float(clean.mean()), float(visible), error)
            assert measured == (obs["joint_fidelity"], obs["work_zero"],
                                obs["visibility"], obs["phase_error_rad"])
            print(f"  {obs['data']} {obs['labels']} {mode}: "
                  f"F, P0, visibility, phase error (rad) = {measured}")


def check_fusion_boundary():
    """Supplementary Eq. (75). Apply each fused prediction by XOR to an occupied output word."""
    q = ratings.Q
    cases = list(product((q, 5*q), (q, 5*q), (-4*q, -3, -2, -1, 0, 1, 2, 3, 4*q), range(5), range(5)))
    exact = [min(5*q, max(q, a + round(Fraction(w*(b-a) + k*d, 4)))) for a, b, d, w, k in cases]
    width, ops = tape("rating_fusion")
    assert width == 786 and Counter(map(len, ops)) == {1:588, 2:8074, 3:2924}
    lane_mask = (1 << len(cases)) - 1
    state = [0] * width
    offsets = (0, 20, 40, 63, 67, 71)
    for column, (start, end) in zip(zip(*cases), zip(offsets, offsets[1:])):
        put_word(state, range(start, end), column)
    output = range(71, 91)
    for bit, wire in enumerate(output):
        state[wire] = lane_mask // 3 if bit % 2 else lane_mask
    target = state.copy()
    put_word(target, output, get_word(state, output, len(cases)) ^ np.array(exact))
    execute(state, ops, lane_mask)
    assert state == target
    print(f"Q16 fusion, {len(ops)} gates, {width} qubits. Fusion boundary: {len(cases)} nonzero-output test cases verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-only", action="store_true", help="skip the Q16 fusion boundary test")
    args = parser.parse_args()
    report = json.loads((HERE / "rating_reproduction_reference.json").read_text(encoding="utf8"))
    name = "phase_inputs.npz"
    assert hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() == report["provided_inputs"][name]
    for name, expected in report["gate_tapes"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name
    check_phase(report)
    if not args.phase_only:
        check_fusion_boundary()


if __name__ == "__main__":
    main()
