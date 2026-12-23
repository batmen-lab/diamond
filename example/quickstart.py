"""Run Diamond on the F1 benchmark with XGBoost and held-out TreeSHAP scores."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdr_control import discover_interactions
from simulation.gen_Y import generate_interaction_response


def benchmark(seed=0):
    """Return original features, matched knockoffs and a one-dimensional target."""
    rng = np.random.default_rng(seed)
    names = [f"X{i + 1}" for i in range(20)]
    x = pd.DataFrame(rng.uniform(size=(5000, 20)), columns=names)
    # Independent copies are valid here because the features are independent
    # with known distributions. See tabular_data.ipynb for correlated inputs.
    xk = pd.DataFrame(rng.uniform(size=x.shape), columns=names)
    y, _, _ = generate_interaction_response(x.to_numpy(), func_num=1)
    return x, xk, y.ravel()


def tree_scores(model, held_out):
    """Mean absolute TreeSHAP scores for a fitted single-output XGBoost model."""
    booster = model.get_booster()
    data = xgb.DMatrix(held_out, nthread=1)
    # The last contribution and final row/column represent the model bias.
    contributions = booster.predict(data, pred_contribs=True)
    if contributions.ndim != 2:
        raise ValueError("Use a regression or binary classification model.")
    interactions = booster.predict(data, pred_interactions=True)
    return (np.abs(contributions[:, :-1]).mean(axis=0),
            np.abs(interactions[:, :-1, :-1]).mean(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-fdr", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=ROOT / "output/tutorials/f1_pairs.csv")
    args = parser.parse_args()

    x, xk, y = benchmark()
    design = pd.concat([x, xk.add_prefix("knockoff_")], axis=1)
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                             tree_method="hist", n_jobs=1, random_state=0)
    model.fit(design.iloc[:-512], y[:-512])
    attrs, scores = tree_scores(model, design.iloc[-512:])
    pairs = discover_interactions(attrs, scores, x.columns, target_fdr=args.target_fdr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False)
    hits = pairs.loc[pairs.selected]
    print(f"Selected {len(hits)} of {len(pairs)} pairs at target FDR {args.target_fdr:g}.")
    if not hits.empty:
        print(hits[["feature_1", "feature_2", "score", "q_value"]].round(4).to_string(index=False))
    print(f"All pairs saved to {args.output}")


if __name__ == "__main__":
    main()
