"""Read-only CICIDS17 split diagnostics; prints results and writes no files."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_cicids17 import LABELS, load_cicids17  # noqa: E402


def exact_row_keys(rows):
    """Return byte keys after canonicalizing NaN and signed zero for exact row matches."""
    values = np.ascontiguousarray(np.asarray(rows, dtype=np.float32)).copy()
    values[np.isnan(values)] = np.float32(np.inf)  # loader already converts infinities to NaN
    values[values == 0] = np.float32(0)  # treat -0.0 and +0.0 as the same numeric value
    row_type = np.dtype((np.void, values.dtype.itemsize * values.shape[1]))
    return values.view(row_type).reshape(-1)


def main():
    data_dir = ROOT / "data" / "raw" / "cicids17"
    csv_paths = sorted(path for path in data_dir.rglob("*.csv") if path.is_file())
    if not csv_paths:
        raise FileNotFoundError(f"No CICIDS17 CSV files found under {data_dir}")

    x_train, y_train, x_test, y_test, _features, metadata = load_cicids17(csv_paths, seed=42)

    train_keys = exact_row_keys(x_train)
    test_keys = exact_row_keys(x_test)
    train_key_set = set(train_keys.tolist())
    shared_keys = train_key_set.intersection(test_keys.tolist())
    matching_test_rows = sum(key in train_key_set for key in test_keys.tolist())

    train_counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=len(LABELS))
    test_counts = np.bincount(np.asarray(y_test, dtype=np.int64), minlength=len(LABELS))

    print("CICIDS17 split diagnostics")
    print(f"Train rows: {len(x_train)}")
    print(f"Test rows: {len(x_test)}")
    print(f"Features retained: {x_train.shape[1]}")
    print(f"Unique exact row patterns shared: {len(shared_keys)}")
    print(f"Test rows matching any training row: {matching_test_rows}")
    print("Train class counts:")
    for label, count in zip(LABELS, train_counts):
        print(f"  {label}: {int(count)}")
    print("Test class counts:")
    for label, count in zip(LABELS, test_counts):
        print(f"  {label}: {int(count)}")
    print("Features dropped by preprocessing:")
    print(f"  Constant: {metadata.get('constant_features', [])}")
    print(f"  Exact duplicates: {metadata.get('duplicate_features', [])}")
    print(f"  Excluded port identifiers: {metadata.get('excluded_port_identifiers', [])}")


if __name__ == "__main__":
    main()
