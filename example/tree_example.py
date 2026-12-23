"""Small CPU simulations for the additive and single-interaction notebooks."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import xgboost as xgb


def sample(seed, n=4096, p=20):
    """Draw independent features and an independent copy from the same law."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, p))
    knockoffs = rng.uniform(-1, 1, size=(n, p))
    return x, knockoffs


def main_effects(x):
    """Only the first six features affect this response. Each enters separately."""
    x1, x2, x3, x4, x5, x6 = x[:, :6].T
    return 2 * x1 + 1.5 * x2 + np.sin(np.pi * x3) + x4**2 - x5 + 0.5 * x6


def tree_scores(x, knockoffs, y, seed):
    """Fit on the training rows and compute mean absolute TreeSHAP scores."""
    design = np.column_stack([x, knockoffs])
    # Reserve the last 256 independent rows for explaining predictions.
    model = xgb.XGBRegressor(n_estimators=80, max_depth=4, learning_rate=0.1,
                             tree_method="hist", n_jobs=1, random_state=seed)
    model.fit(design[:-256], y[:-256])
    test = xgb.DMatrix(design[-256:], nthread=1)
    booster = model.get_booster()
    # XGBoost appends a bias row/column. Neither is a feature.
    phi = booster.predict(test, pred_contribs=True)[:, :-1]
    pairs = booster.predict(test, pred_interactions=True)[:, :-1, :-1]
    return np.abs(phi).mean(axis=0), np.abs(pairs).mean(axis=0)


def save_scores(folder, seed, attributions, interactions, true_pairs):
    """Write the score format expected by src/fdr_control.py (zero-based indices)."""
    p = len(attributions) // 2
    originals = range(p)
    controls = range(p, 2 * p)
    # Truth is used to evaluate discoveries. Calibration uses no true-pair labels.
    record = {
        "seed": seed, "func_num": "_demo",
        "feat_names": [f"X{i + 1}" for i in originals],
        "true_indices": list(range(6)),
        "true_pairs": true_pairs,
        "false_pairs": [pair for pair in combinations(originals, 2) if pair not in true_pairs],
        "original_knockoff_pairs": [(i, j) for i in originals for j in controls if j != i + p],
        "knockoff_knockoff_pairs": list(combinations(controls, 2)),
        "attributions": attributions.tolist(),
        "interactions": interactions.tolist(),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"seed{seed}.json").write_text(json.dumps(record))
