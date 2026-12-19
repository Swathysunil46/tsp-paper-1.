"""List correctly classified non-Normal CICIDS17 test rows and attack flips.

Reads the saved CICIDS17 test samples and four saved models. It does not train,
evaluate/save metrics, or modify artifacts. Run from any directory with:
    python diagnostics/attack_demo_candidates.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    import tensorflow as tf

    from config import ATTACK_EPS, DATASETS, MODEL_NAMES, PGD_MAX_ITER, PGD_STEP_SIZE
    from src.attacks import generate

    folder = ROOT / "artifacts" / "cicids17"
    sample_path = folder / "test_samples.npz"
    model_keys = ("baseline", "fgsm", "pgd", "cf_aug")
    model_paths = {name: folder / f"{key}.keras" for name, key in zip(MODEL_NAMES, model_keys)}
    missing = [str(path) for path in [sample_path, *model_paths.values()] if not path.exists()]
    if missing:
        raise FileNotFoundError("Required saved CICIDS17 files are missing: " + ", ".join(missing))

    with np.load(sample_path) as saved:
        x_test = np.asarray(saved["X"], dtype=np.float32)
        y_test = np.asarray(saved["y"], dtype=np.int64)

    classes = DATASETS["cicids17"]["classes"]
    models = {
        name: tf.keras.models.load_model(path, compile=False)
        for name, path in model_paths.items()
    }

    baseline_probabilities = models["Baseline"].predict(x_test, batch_size=2048, verbose=0)
    baseline_predictions = np.argmax(baseline_probabilities, axis=1)
    candidate_indices = np.flatnonzero(
        (y_test != 0)
        & (baseline_predictions == y_test)
        & (baseline_probabilities.max(axis=1) < 0.99)
    )[:15]

    print("CICIDS17 test rows: first 15 non-Normal rows correctly predicted by Baseline with confidence < 0.99")
    if not len(candidate_indices):
        print("No rows match the requested filter.")
        return

    x = x_test[candidate_indices]
    y = y_test[candidate_indices]
    original_predictions = {
        name: np.argmax(model.predict(x, batch_size=256, verbose=0), axis=1)
        for name, model in models.items()
    }

    print("\nSelected samples")
    print("index\ttrue class\tBaseline confidence")
    for j, idx in enumerate(candidate_indices):
        confidence = float(baseline_probabilities[idx, baseline_predictions[idx]])
        print(f"{int(idx)}\t{classes[int(y[j])] }\t{confidence:.6f}")

    print("\nAttack flips (Y means attacked prediction differs from that model's original prediction)")
    print("index\tattack\tepsilon\tBaseline\tAT-FGSM\tAT-PGD\tCF-Aug")
    for kind in ("FGSM", "PGD"):
        for epsilon in (0.01, 0.03, 0.05):
            adversarial = generate(
                models["Baseline"],
                x,
                y,
                kind,
                eps=epsilon,
                step_size=PGD_STEP_SIZE,
                max_iter=PGD_MAX_ITER,
            )
            after = {
                name: np.argmax(model.predict(adversarial, batch_size=256, verbose=0), axis=1)
                for name, model in models.items()
            }
            for j, idx in enumerate(candidate_indices):
                flips = ["Y" if after[name][j] != original_predictions[name][j] else "N" for name in MODEL_NAMES]
                print(f"{int(idx)}\t{kind}\t{epsilon:.2f}\t" + "\t".join(flips))

    print("\nAttack source: Baseline; test-row labels are supplied to the untargeted attack, as in the app.")
    print(f"PGD settings: step_size={PGD_STEP_SIZE:g}, max_iter={PGD_MAX_ITER}; epsilon={ATTACK_EPS:g} is the app default.")


if __name__ == "__main__":
    main()
