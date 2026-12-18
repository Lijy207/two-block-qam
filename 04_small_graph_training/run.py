"""Compile and replay the ordinal single-threshold training cases of Supplementary Methods 5."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import small_cases
import small_training

HERE = Path(__file__).resolve().parent


def small(full):
    rows = json.loads((HERE / 'small_graph_reference.json').read_text(encoding='utf-8'))
    with TemporaryDirectory() as scratch:
        small_training.HERE = Path(scratch)
        for row in rows if full else rows[:1]:
            size, rounds = row['size'], row['rounds']
            edges = small_cases.edges if size == 6 else small_training.EDGES
            cases = small_cases.cases if size == 6 else None
            graph = small_training.write(rounds, edges)
            actual = small_training.replay(graph, rounds, edges, cases)
            assert all(actual[key] == value for key, value in row.items() if key != 'size')
            assert actual['all_round_states_verified'] and actual['returned_initial_inputs_and_clean_work']
            print(f"{size}x{size}, {rounds} rounds, {actual['n_cases']} cases, native gates {sum(actual['counts'].values())}, qubits {actual['width']}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--full', action='store_true', help='test all three small rating-graph configurations')
    args = p.parse_args()
    small(args.full)
