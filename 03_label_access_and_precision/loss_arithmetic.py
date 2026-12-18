"""Fig. 4d. Arithmetic controls for the six-fractional-bit loss family."""
import sys
from pathlib import Path

from model_bits import statistics
from loss_circuit import lower
from penalty_circuit import compile_table

# Reuse the same signed arithmetic primitives as the descriptor loader in Fig. 2.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_multitask_and_objective_reuse"))
import shared_targets as circuit


def compile_arithmetic(count, addr, rounds):
    """Build an equivalent-output 2-by-3 arithmetic tape with a folded workspace."""
    f = 6
    model = circuit.Module("two-level-ratings", [addr] + [6 + f]*5 + [6] + [3]*6)
    words, valid, ratings = model.words[1:6], model.words[6], model.words[7:]
    deltas = []
    for cell, (mask, rating) in enumerate(zip(valid, ratings)):
        delta = [-1] * (6 + f)  # -1 is the Boolean zero in the source graph.
        # The certified two-round circuit also specializes the known missing cell.
        # The original four-round control uses the general mask logic on that cell.
        if rounds != 2 or cell != 2:
            for s, word in enumerate(words):
                flag = mask
                for i, wire in enumerate(rating):
                    flag = model.both(flag, wire if s >> i & 1 else model.inv(wire))
                delta = [model.xor(x, model.both(flag, y)) for x, y in zip(delta, word)]
        deltas.append(delta)
    model.outputs = circuit.train_from_differences(model, 2, 3, rounds, deltas, f)
    tape, _, targets = circuit.circuit(model)
    ops, copy = circuit.graph(tape, targets)
    body, copy, targets, width, _ = lower(model.nin, ops, targets, copy, None)
    table = [[(v >> j) & 1 for v in statistics(tag, f) for j in range(6 + f)]
             for tag in range(count)]
    selector, _ = compile_table(table, model.words[0], sum(words, []),
                                list(range(width, width+addr-1)))
    width = max(width, 1 + max(max(op) for op in selector))
    return selector + body + copy + body[::-1] + selector[::-1], width, model, targets
