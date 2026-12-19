"""Guard the NSL-KDD CF-Aug target counts after a real CF regeneration."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from config import ROOT, CF_TARGET_COUNTS, DATASETS


def test_nslkdd_generated_counterfactuals_reach_half_of_target_deficit():
    folder = ROOT / 'artifacts' / 'nslkdd'
    cf_path = folder / 'counterfactuals.npz'
    counts_path = folder / 'augmentation_counts.csv'
    if not cf_path.exists() or not counts_path.exists():
        pytest.skip('Run python run_all.py --dataset nslkdd --regenerate-cf first')

    generated = np.load(cf_path)['y']
    counts = pd.read_csv(counts_path)
    baseline = counts[counts.model == 'Baseline'].set_index('class')['count']
    augmented = counts[counts.model == 'CF-Aug'].set_index('class')['count']
    targets = CF_TARGET_COUNTS['nslkdd']
    classes = DATASETS['nslkdd']['classes']
    generated_by_class = np.bincount(generated.astype(int), minlength=len(classes))

    shortfalls = []
    for i, cls in enumerate(classes):
        target_added = max(0, targets[i] - int(baseline[cls]))
        minimum_generated = int(np.ceil(.5 * target_added))
        minimum_augmented = int(np.ceil(.5 * targets[i]))
        if generated_by_class[i] < minimum_generated or int(augmented[cls]) < minimum_augmented:
            shortfalls.append(
                f'{cls}: generated {generated_by_class[i]}/{target_added} '
                f'(minimum {minimum_generated}); CF-Aug {int(augmented[cls])}/{targets[i]} '
                f'(minimum {minimum_augmented})'
            )
    assert not shortfalls, 'CF-Aug reached less than 50% of its Table 4 targets: ' + '; '.join(shortfalls)
