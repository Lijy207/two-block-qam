"""Accuracy fixtures and independent high-precision certificates for the author updates."""
from pathlib import Path
import json
import numpy as np

import model_bits as loss
import penalty_circuit as penalty


def read(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf8"))


def penalty_models(x, f=None):
    if f is None:
        return np.stack([penalty.reference_grid_sweeps(x, [penalty.penalty(i,v) for v in range(5)], 1000) for i in range(16)])
    return np.stack([penalty.reference_grid_sweeps(x, [0,*np.cumsum(penalty.slopes(i,f))], 1<<f) for i in range(16)])


def verify_precision(archive):
    inputs = read("scoring_inputs.json")
    expect = read("precision_checks.json")
    original=archive-3
    exact_penalty=penalty_models(original)
    truth_tables=[loss.reference_table(i,75) for i in range(16)]
    assert all(np.array_equal(table,loss.reference_table(i,110)) for i,table in enumerate(truth_tables))
    exact_loss=np.stack([loss.model(archive,t) for t in truth_tables])
    def query(models,kind):
        return models[:,:,-1] if kind=="loss" else models[:,:,0]*models[:,:,4]>0
    observed=[]
    for f in range(17):
        pq=penalty_models(original,f)
        observed.append(dict(f=f,prediction_errors=int((query(pq,"penalty")!=query(exact_penalty,"penalty")).sum()),
                             model_errors=int((pq!=exact_penalty).any(axis=2).sum())))
        if f not in (0,2,6):
            continue
        ls=np.stack([loss.model(archive, loss.quant_table(loss.statistics(i,f),f)) for i in range(16)])
        for kind,x,y in (("penalty",pq,exact_penalty),("loss",ls,exact_loss)):
            for row in (r for r in expect["by_precision"][kind] if r["f"]==f):
                k=row["count"]
                predicted=query(x[:k],kind)
                assert predicted.size==row["decisions"]
                assert int((predicted!=query(y[:k],kind)).sum())==row["different_predictions"]
                assert int((x[:k]!=y[:k]).any(axis=2).sum())==row["different_model_records"]
                rate=100*row["different_predictions"]/predicted.size
                print(f"Fig. 4a,b {kind} f={f} K={k} threshold disagreements={rate:.2f}%")
    assert observed==expect["bit_sweep"]
    print("Fig. 4c (fractional bits, threshold disagreements, model disagreements)",
          [(row["f"], row["prediction_errors"], row["model_errors"]) for row in observed])

    # Supplementary Methods 6 compares predictive accuracy with exact recovery.
    # Use the same held-out cell in both models, and keep the cohorts separate.
    ratings = np.array(inputs["heldout"])
    synthetic = np.array(inputs["synthetic"], dtype=bool)
    assert len(ratings) == len(archive) == len(synthetic)
    exact = np.clip(3 + exact_penalty[:,:,0]*exact_penalty[:,:,4], 1, 5)
    lower_errors = 0
    checked = 0
    for f in (0,2,6):
        models = penalty_models(original, f)
        scores = np.clip(3 + models[:,:,0]*models[:,:,4], 1, 5)
        for row in (r for r in expect["heldout"] if r["f"] == f):
            k = row["K"]
            mask = synthetic if row["cohort"] == "synthetic" else ~synthetic
            def errors(predictions):
                residual = (predictions[:k,mask] - ratings[mask]).ravel()
                assert len(residual) == row["n"]
                return [int(abs(residual).sum()), int(residual @ residual)]
            actual = errors(scores)
            reference = errors(exact)
            assert actual == row["fixed_error_sums"]
            if all(x < y for x, y in zip(actual, reference)):
                assert (models[:k,mask] != exact_penalty[:k,mask]).any()
                lower_errors += 1
            checked += 1
    assert checked == 30 and lower_errors > 0
    print(f"Supplementary Methods 6: {lower_errors}/{checked} penalty settings had both"
          " lower MAE and lower RMSE than the exact rational reference.")
