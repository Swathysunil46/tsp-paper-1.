"""Export real, training-only NSL-KDD data for the offline visual model.

The script reads existing training artifacts and KDDTrain+_20Percent only.
It never opens evaluation inputs or reruns evaluation/training.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "visual"
ART = ROOT / "artifacts" / "nslkdd"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from config import CF_TARGET_COUNTS, SEED, VALIDATION_FRACTION  # noqa: E402
from src.data_nslkdd import ATTACKS, NSL_COLUMNS  # noqa: E402
from src.preprocessing import split_scale  # noqa: E402
from src.counterfactuals import Feasibility  # noqa: E402
from src.report import TARGETS  # noqa: E402

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
MODELS = ["Baseline", "AT-FGSM", "AT-PGD", "CF-Aug"]


def training_matrix():
    """Rebuild the pipeline's fit/validation matrices from its training file only."""
    raw = pd.read_csv(ROOT / "data" / "raw" / "KDDTrain+_20Percent.txt", names=NSL_COLUMNS)
    labels = raw.label.astype(str).str.strip().str.rstrip(".").str.lower()
    mapped = labels.map(lambda name: "Normal" if name == "normal" else ATTACKS.get(name, "UNKNOWN"))
    if (mapped == "UNKNOWN").any():
        raise ValueError("Unmapped labels in the training input")
    y = mapped.map({name: i for i, name in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    frame = raw.drop(columns=["label", "difficulty"])
    cats = ["protocol_type", "service", "flag"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(frame[cats])
    encoded = encoder.transform(frame[cats])
    feature_names = list(frame.drop(columns=cats).columns) + list(encoder.get_feature_names_out(cats))
    x = pd.concat([
        frame.drop(columns=cats).reset_index(drop=True),
        pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cats)),
    ], axis=1).astype("float32").to_numpy()
    xtr, _xval, ytr, _yval, scaler, imputer = split_scale(
        x, y, VALIDATION_FRACTION, SEED, return_imputer=True
    )
    return xtr.astype("float32"), ytr.astype(np.int64), feature_names, scaler


def load_feasibility(features):
    info = json.loads((ART / "feature_constraints.json").read_text(encoding="utf-8"))
    return Feasibility(
        binary=tuple(info["binary"]),
        integer_transforms=tuple(tuple(row) for row in info["integer_transforms"]),
        onehot_groups=tuple(tuple(group) for group in info["onehot_groups"]),
        immutable=tuple(info["immutable"]),
        tau=float(info["tau"]),
    )


def predict(model, values):
    return model(tf.convert_to_tensor(np.asarray(values, dtype=np.float32)), training=False).numpy()


def replay_seed(model, original, seed, count, class_label, settings, feasibility):
    """Replay the stored batched restart search and retain its real update paths."""
    x = np.asarray(original, dtype=np.float32)
    probabilities = predict(model, x[None])[0]
    base = int(np.argmax(probabilities))
    order = np.argsort(probabilities)
    default_target = int(order[-2])
    count = int(count)
    latent = np.tile(x, (count, 1)).astype(np.float32)
    targets = np.full(count, default_target, dtype=np.int32)
    for restart in range(1, count):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), restart]))
        latent[restart] += rng.normal(0., settings["step_size"] * .25, size=x.shape).astype(np.float32)
        if settings["target_strategy"] == "restart":
            targets[restart] = int(rng.choice(order[:-1]))
    z = np.stack([feasibility.project(row, x) for row in latent]).astype(np.float32)
    init_probs = predict(model, z)
    init_raw_probs = predict(model, latent)
    init_labels = np.argmax(init_probs, axis=1)
    init_raw_labels = np.argmax(init_raw_probs, axis=1)
    active = np.asarray([
        (np.abs(row - x).sum() <= settings["tau"] + 1e-8 and label == base)
        for row, label in zip(z, init_labels)
    ], dtype=bool)
    paths = [[] for _ in range(count)]
    for idx in range(count):
        paths[idx].append({
            "iteration": 0, "rawPrediction": int(init_raw_labels[idx]),
            "projectedPrediction": int(init_labels[idx]),
            "rawProbabilities": init_raw_probs[idx].astype(float).tolist(),
            "projectedProbabilities": init_probs[idx].astype(float).tolist(),
            "rawL1": float(np.abs(latent[idx] - x).sum()),
            "l1": float(np.abs(z[idx] - x).sum()),
            "rawValues": latent[idx].astype(float), "values": z[idx].astype(float),
        })

    for iteration in range(settings["iterations"]):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        current = tf.convert_to_tensor(z[ids])
        current_targets = targets[ids].copy()
        if settings["target_strategy"] == "least_dynamic":
            current_targets = np.argmin(predict(model, z[ids]), axis=1).astype(np.int32)
        elif settings["target_strategy"] == "dynamic_second":
            current_targets = np.argsort(predict(model, z[ids]), axis=1)[:, -2].astype(np.int32)
        with tf.GradientTape() as tape:
            tape.watch(current)
            current_probs = model(current, training=False)
            objective = tf.gather(current_probs, tf.fill([len(ids)], base), axis=1, batch_dims=1) - tf.gather(
                current_probs, tf.convert_to_tensor(current_targets), axis=1, batch_dims=1
            )
            objective = tf.reduce_sum(objective)
        grads = tape.gradient(objective, current).numpy()
        moved_ids, raw_updates, projected_updates = [], [], []
        for local, restart in enumerate(ids):
            score = np.abs(grads[local])
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(restart), iteration]))
            if settings["selection_noise"]:
                score = score * (1 + rng.uniform(-settings["selection_noise"], settings["selection_noise"], size=score.shape))
            k = max(1, min(int(settings["top_k_by_class"].get(str(int(class_label)), settings["top_k"])), len(score)))
            chosen = np.argpartition(score, -k)[-k:]
            direction = -np.sign(grads[local, chosen])
            if not np.any(direction):
                chosen = np.array([int(rng.integers(x.size))])
                direction = np.array([rng.choice([-1., 1.])])
            alpha = float(settings["step_size"])
            candidate_z = None
            candidate_latent = None
            for _ in range(12):
                trial_latent = latent[restart].copy()
                trial_latent[chosen] += alpha * direction
                projected = feasibility.project(trial_latent, x)
                if np.abs(projected - x).sum() <= settings["tau"] + 1e-8:
                    candidate_z, candidate_latent = projected, trial_latent
                    break
                alpha *= .5
            if candidate_z is None:
                active[restart] = False
                continue
            moved_ids.append(restart)
            raw_updates.append(candidate_latent)
            projected_updates.append(candidate_z)
        if not moved_ids:
            continue
        raw_updates = np.asarray(raw_updates, dtype=np.float32)
        projected_updates = np.asarray(projected_updates, dtype=np.float32)
        raw_probs = predict(model, raw_updates)
        projected_probs = predict(model, projected_updates)
        for j, restart in enumerate(moved_ids):
            latent[restart] = raw_updates[j]
            z[restart] = projected_updates[j]
            raw_label = int(np.argmax(raw_probs[j]))
            projected_label = int(np.argmax(projected_probs[j]))
            paths[restart].append({
                "iteration": iteration + 1, "rawPrediction": raw_label,
                "projectedPrediction": projected_label,
                "rawProbabilities": raw_probs[j].astype(float).tolist(),
                "projectedProbabilities": projected_probs[j].astype(float).tolist(),
                "rawL1": float(np.abs(raw_updates[j] - x).sum()),
                "l1": float(np.abs(projected_updates[j] - x).sum()),
                "rawValues": raw_updates[j].astype(float), "values": projected_updates[j].astype(float),
            })
            if projected_label != base:
                active[restart] = False
    return paths


def rounded(values, places=6):
    return np.round(np.asarray(values, dtype=float), places).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    xtr, ytr, features, _scaler = training_matrix()
    feasibility = load_feasibility(features)
    settings = json.loads((ART / "cf_search_settings.json").read_text(encoding="utf-8"))
    settings["top_k_by_class"] = settings.get("per_class_top_k", {})
    model = tf.keras.models.load_model(ART / "baseline.keras", compile=False)
    cf = np.load(ART / "counterfactuals.npz")
    cf_x, cf_y, cf_source = cf["x"], cf["y"].astype(int), cf["source"]
    counts_table = {}
    with (ART / "augmentation_counts.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == "CF-Aug":
                counts_table[row["class"]] = int(row["count"])
    fit_counts = np.bincount(ytr, minlength=5)
    generated_counts = np.bincount(cf_y, minlength=5)
    target_counts = CF_TARGET_COUNTS["nslkdd"]

    metrics = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    paper = TARGETS["nslkdd"]["metrics"]
    metric_data = {
        "models": MODELS,
        "metrics": {model_name: {metric: float(metrics[model_name][metric]) for metric in ("OA", "WeightedF1", "MacroF1")} for model_name in MODELS},
        "paper": {model_name: {metric: float(paper[metric][i]) for metric in ("OA", "WeightedF1", "MacroF1")} for i, model_name in enumerate(MODELS)},
        "source": "Existing artifacts/nslkdd/metrics.json; values reproduced here as saved, without reevaluation.",
    }
    coverage = []
    for i, cls in enumerate(CLASSES):
        coverage.append({
            "class": cls,
            "generated": int(generated_counts[i]),
            "targetAdditions": int(max(0, target_counts[i] - fit_counts[i])),
            "cfAugAchieved": int(counts_table[cls]),
            "table4Target": int(target_counts[i]),
        })

    # Select real generated rows, spread across source seeds; U2R and Probe are required.
    candidate_indices = []
    for cls in range(5):
        ids = np.flatnonzero(cf_y == cls)
        if not len(ids):
            raise ValueError(f"No saved real CFs for {CLASSES[cls]}")
        want = min(4, len(ids))
        # Prefer distinct source vectors before adding a second restart from one seed.
        selected, seen = [], set()
        for idx in ids:
            key = np.asarray(cf_source[idx], dtype=np.float32).tobytes()
            if key not in seen:
                selected.append(int(idx)); seen.add(key)
            if len(selected) == want:
                break
        if len(selected) < want:
            for idx in ids:
                if int(idx) not in selected:
                    selected.append(int(idx))
                if len(selected) == want:
                    break
        candidate_indices.extend(selected)

    examples = []
    seed_cache = {}
    for cf_idx in candidate_indices:
        cls = int(cf_y[cf_idx]); source = np.asarray(cf_source[cf_idx], dtype=np.float32)
        # Match exact fit rows, including label, then replay their seeded restart stream.
        matches = np.flatnonzero((ytr == cls) & np.all(np.isclose(xtr, source, rtol=0, atol=1e-7), axis=1))
        found = None
        for train_index in matches:
            cache_key = int(train_index)
            if cache_key not in seed_cache:
                budget = int(settings["per_class_attempts"][str(cls)])
                remaining = max(1, int(target_counts[cls] - fit_counts[cls]))
                n_restarts = min(budget, remaining)
                settings_for_seed = dict(settings)
                settings_for_seed["top_k_by_class"] = settings.get("per_class_top_k", {})
                # Store original model paths in full precision; round only at serialization.
                seed_cache[cache_key] = replay_seed(model, xtr[train_index], SEED + int(train_index), n_restarts, cls, settings_for_seed, feasibility)
            for restart, path in enumerate(seed_cache[cache_key]):
                if np.allclose(path[-1]["values"], cf_x[cf_idx], rtol=0, atol=1e-7):
                    found = (int(train_index), restart, path)
                    break
            if found is not None:
                break
        if found is None:
            raise RuntimeError(f"Could not exactly replay saved CF row {cf_idx}; no illustrative substitute is allowed")
        train_index, restart, path = found
        start = xtr[train_index]
        final = np.asarray(path[-1]["values"], dtype=np.float32)
        changed = np.flatnonzero(np.abs(final - start) > 1e-7)
        order = changed[np.argsort(np.abs(final[changed] - start[changed]))[::-1]][:10]
        details = []
        for feature_index in order:
            details.append({
                "name": features[int(feature_index)], "from": float(start[feature_index]),
                "to": float(final[feature_index]), "index": int(feature_index),
            })
        serialized_path = []
        for point in path:
            values = np.asarray(point["values"])
            raw_values = np.asarray(point["rawValues"])
            serialized_path.append({
                "iteration": point["iteration"],
                "rawPrediction": CLASSES[point["rawPrediction"]],
                "projectedPrediction": CLASSES[point["projectedPrediction"]],
                "rawProbabilities": rounded(point["rawProbabilities"], 5),
                "projectedProbabilities": rounded(point["projectedProbabilities"], 5),
                "rawL1": round(point["rawL1"], 6), "l1": round(point["l1"], 6),
                "rawValues": rounded(raw_values[order], 6),
                "values": rounded(values[order], 6),
            })
        before_probs = predict(model, start[None])[0]
        after_probs = predict(model, final[None])[0]
        raw_flip = path[-1]["rawPrediction"] != CLASSES[int(np.argmax(before_probs))]
        projected_flip = path[-1]["projectedPrediction"] != CLASSES[int(np.argmax(before_probs))]
        examples.append({
            "id": f"train-{train_index:05d}-cf-{cf_idx:05d}", "class": CLASSES[cls],
            "seedIndex": int(train_index), "restart": int(restart),
            "originalFeatures": details,
            "baselineBefore": rounded(before_probs, 5), "baselineAfter": rounded(after_probs, 5),
            "finalValues": [item["to"] for item in details],
            "l1": round(float(np.abs(final - start).sum()), 6),
            "changedFeatures": int(len(changed)),
            "rawFlip": bool(raw_flip), "projectedFlip": bool(projected_flip),
            "rawPrediction": path[-1]["rawPrediction"], "projectedPrediction": path[-1]["projectedPrediction"],
            "trajectory": serialized_path,
        })

    data = {
        "dataset": "NSL-KDD", "classes": CLASSES, "metrics": metric_data,
        "coverage": coverage, "examples": examples,
        "search": {
            "tau": float(settings["tau"]), "stepSize": float(settings["step_size"]),
            "iterations": int(settings["iterations"]), "topK": int(settings["top_k"]),
            "selectionNoise": float(settings["selection_noise"]),
            "targetStrategy": settings["target_strategy"],
            "perClassAttempts": settings["per_class_attempts"],
            "perClassTopK": settings.get("per_class_top_k", {}),
            "calibrationSource": settings.get("calibration_source"),
        },
        "provenance": {
            "split": "Training fit rows only. Features are reconstructed from KDDTrain+_20Percent and the saved pipeline split seed.",
            "metrics": "Read from the existing metrics.json only; evaluation was not run by this exporter.",
            "examples": "Saved CFs were matched to their exact training source and their seeded search trajectories replayed against the saved baseline model.",
            "warning": "The historical metrics artifact had prior test-split access, disclosed in REPRODUCTION_REPORT.md; this export does not inspect test files or test-sample artifacts.",
        },
    }
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT / 'data.json'} with {len(examples)} replayed training-set examples")


if __name__ == "__main__":
    main()
