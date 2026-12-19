"""Diagnose the current NSL-KDD CF search on every training row (never test rows)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import ROOT, SEED, VALIDATION_FRACTION, DATASETS, CF_TAU, CF_STEP_SIZE, CF_MAX_ITER
from src.data_nslkdd import load_nslkdd
from src.preprocessing import split_scale
from src.counterfactuals import Feasibility, _compiled_ops


def main():
    raw = ROOT / "data" / "raw"
    x, y, _, _, features, _ = load_nslkdd(raw / "KDDTrain+_20Percent.txt", raw / "KDDTest+.txt")
    xtr, _, ytr, _, scaler, imputer = split_scale(
        np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64),
        VALIDATION_FRACTION, SEED, return_imputer=True,
    )
    # Reproduce the exact feature constraints recorded by the completed NSL run.
    meta = json.loads((ROOT / "artifacts" / "nslkdd" / "feature_constraints.json").read_text())
    feasibility = Feasibility(
        binary=tuple(meta["binary"]),
        integer_transforms=tuple(tuple(v) for v in meta["integer_transforms"]),
        onehot_groups=tuple(tuple(g) for g in meta["onehot_groups"]),
        immutable=tuple(meta["immutable"]), tau=CF_TAU,
    )
    model = tf.keras.models.load_model(ROOT / "artifacts" / "nslkdd" / "baseline.keras")
    predict, grad_fn = _compiled_ops(model, xtr.shape[1])
    names = DATASETS["nslkdd"]["classes"]
    no_tau = Feasibility(binary=feasibility.binary, integer=feasibility.integer,
        integer_transforms=feasibility.integer_transforms, onehot_groups=feasibility.onehot_groups,
        immutable=feasibility.immutable, tau=float('inf'))
    stats = {i: dict(seeds=0, raw_flip=0, projected_flip=0, feasible_success=0,
                     integrity_rejected=0, tau_rejected=0, projection_undid_flip=0,
                     iteration_cap=0, raw_dist=[]) for i in range(len(names))}

    for row, label in zip(xtr, ytr):
        s = stats[int(label)]; s["seeds"] += 1
        base = int(np.argmax(predict(tf.convert_to_tensor(row[None])).numpy()[0]))
        z = row.copy(); raw_flipped = False; resolved = False
        for _ in range(CF_MAX_ITER):
            probs, grad = grad_fn(tf.convert_to_tensor(z[None]), tf.convert_to_tensor([base], dtype=tf.int32),
                                   tf.reshape(tf.argmin(probs[0], output_type=tf.int32),[1]))
            candidate = z - CF_STEP_SIZE * np.sign(grad.numpy()[0])
            raw_distance = float(np.abs(candidate - row).sum())
            raw_flip = int(np.argmax(predict(tf.convert_to_tensor(candidate[None])).numpy()[0])) != base
            if raw_flip and not raw_flipped:
                raw_flipped = True; s["raw_flip"] += 1; s["raw_dist"].append(raw_distance)
            projected = feasibility.project(candidate, row)
            projected_flip = int(np.argmax(predict(tf.convert_to_tensor(projected[None])).numpy()[0])) != base
            distance = float(np.abs(projected - row).sum())
            if projected_flip:
                s["projected_flip"] += 1
                if not no_tau.valid(projected, row):
                    s["integrity_rejected"] += 1
                elif distance > feasibility.tau + 1e-8:
                    s["tau_rejected"] += 1
                else:
                    s["feasible_success"] += 1
                resolved = True
                break
            if raw_flip and not projected_flip:
                s["projection_undid_flip"] += 1
            if distance > feasibility.tau + 1e-8:
                resolved = True
                break
            z = projected
        if not resolved:
            s["iteration_cap"] += 1

    rows = []
    for i, name in enumerate(names):
        s = stats[i]; distances = np.asarray(s.pop("raw_dist"), dtype=float)
        rows.append({
            "class": name, "seeds_tried": s["seeds"], "flipped_before_projection": s["raw_flip"],
            "still_flipped_after_projection": s["projected_flip"], "feasible_success_within_tau": s["feasible_success"],
            "rejected_by_tau": s["tau_rejected"], "rejected_by_integrity": s["integrity_rejected"],
            "projection_undid_flip": s["projection_undid_flip"], "hit_iteration_cap": s["iteration_cap"],
            "successful_unconstrained_l1_median": float(np.median(distances)) if len(distances) else None,
            "successful_unconstrained_l1_p95": float(np.percentile(distances, 95)) if len(distances) else None,
        })
    table = pd.DataFrame(rows)
    out = ROOT / "artifacts" / "nslkdd" / "cf_diagnostics.csv"
    out.parent.mkdir(parents=True, exist_ok=True); table.to_csv(out, index=False)
    print(f"Current settings: tau={CF_TAU}, step_size={CF_STEP_SIZE}, iteration_cap={CF_MAX_ITER}, one deterministic restart per training seed")
    print(table.to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
