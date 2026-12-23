import argparse
import json
from numbers import Real
import os
import random

import numpy as np
import pandas as pd
from pygam import LinearGAM
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from models import model_utils


def _feature_names(data):
    """Label the p original features followed by the p knockoffs."""
    if 'feat_names' in data:
        names = data['feat_names']
        return names + [f'knockoff_{name}' for name in names]
    p = len(data['attributions']) // 2
    return [f'feature_{i}' for i in range(p)] + [f'knockoff_{i}' for i in range(p)]


def prepare_attribution_dataframe(data: dict) -> pd.DataFrame:
    attributions = np.array(data['attributions'])
    feat_names = _feature_names(data)
    attribution_records = []
    for i, attr in enumerate(attributions):
        record = {
            'seed': data['seed'],
            'dataset': f'F{data["func_num"]}' if 'func_num' in data else data['dataset'],
            'feature': i,
            'name': feat_names[i],
            'attribution': attr,
            'type': 'Original' if i < len(attributions) // 2 else 'Knockoff',
            'subtype': 'True' if i in data['true_indices'] else 'False',
        }
        attribution_records.append(record)
    
    attribution_df = pd.DataFrame(attribution_records)

    return attribution_df


def prepare_interaction_dataframe(data: dict) -> pd.DataFrame:
    attributions = np.array(data['attributions'])
    interactions = np.array(data['interactions'])

    index_groups = {key: [(i, j) for i, j in data[key]] for key in ['true_pairs', 'false_pairs', 'original_knockoff_pairs', 'knockoff_knockoff_pairs']}
    original_pairs = index_groups['true_pairs'] + index_groups['false_pairs']
    knockoff_pairs = index_groups['original_knockoff_pairs'] + index_groups['knockoff_knockoff_pairs']
    feat_names = _feature_names(data)

    interaction_records = []
    for (i, j), subtype in zip(original_pairs + knockoff_pairs, 
                               ['True']*len(index_groups['true_pairs']) + 
                               ['False']*len(index_groups['false_pairs']) + 
                               ['Original-Knockoff']*len(index_groups['original_knockoff_pairs']) + 
                               ['Knockoff-Knockoff']*len(index_groups['knockoff_knockoff_pairs'])):
        '''
        if i > len(attributions) // 2:
            continue
        if i not in data['true_indices'] and j < len(attributions) // 2 and j not in data['true_indices']:
            continue
        '''
        record = {
            'seed': data['seed'],
            'dataset': f'F{data["func_num"]}' if 'func_num' in data else data['dataset'],
            'pair': (i, j),
            'name': f'{feat_names[i]} - {feat_names[j]}',
            'type': 'Original' if (i, j) in original_pairs else 'Knockoff',
            'subtype': subtype,
            'interaction': interactions[i, j],
            'pair_onehot': np.eye(len(attributions))[i] + np.eye(len(attributions))[j],
            'attr_onehot': np.eye(len(attributions))[i] * attributions[i] + np.eye(len(attributions))[j] * attributions[j]
        }

        interaction_records.append(record)

    interaction_df = pd.DataFrame(interaction_records)

    return interaction_df


def calibrate_interactions(attr_onehot, projected_pair_onehot, raw, weights, is_knockoff):
    """Return the log scores, fitted baselines and scores used for ranking.

    Each row of attr_onehot contains the nonnegative global attributions of
    the two endpoints, with zeros elsewhere. is_knockoff marks pairs with
    at least one knockoff. No labels about true interactions enter the fit.
    """
    raw = np.asarray(raw, dtype=float)
    attr_onehot = np.asarray(attr_onehot, dtype=float)
    is_knockoff = np.asarray(is_knockoff, dtype=bool)
    if not (np.isfinite(raw).all() and np.isfinite(attr_onehot).all()):
        raise ValueError("Interaction scores and attributions must be finite.")
    if (raw < 0).any() or (attr_onehot < 0).any():
        raise ValueError("Expected nonnegative mean absolute scores and attributions.")
    if not raw.any():
        # A model with no pairwise contributions has a zero baseline. Avoid
        # fitting a GAM with zero variance, which produces undefined diagnostics.
        return raw.copy(), raw.copy(), raw.copy()

    # The second-largest entry is the smaller endpoint, even when it is zero.
    # It is large only if both features are important.
    weaker = np.partition(attr_onehot, -2, axis=1)[:, -2]
    joint = np.log1p(weaker / max(attr_onehot.max(axis=0).mean(), 1e-12))
    design = np.column_stack([attr_onehot, projected_pair_onehot, joint])
    obs = np.log1p(raw / max(raw.mean(), 1e-12))

    model = LinearGAM(n_splines=6)
    model.fit(design, obs, weights=weights)
    pred = model.predict(design)
    residual = np.maximum(0.0, obs - pred)
    # Empirical adjustment to the ranking, applied once even for two knockoffs.
    residual[is_knockoff] *= 2.0
    return obs, pred, residual


def _calibrate_pairs(attr_onehot, pair_onehot, raw, is_knockoff, model_type, rng):
    """Project pair indicators and fit the same weighted calibration for both APIs."""
    width = pair_onehot.shape[1]
    if model_type in ('mlp', 'transformer'):
        dimension = width // 3
    elif model_type == 'cnn':
        dimension = 3 * width // 2
    else:
        dimension = width
    projected = pair_onehot @ rng.normal(size=(width, dimension))

    original = (~is_knockoff).astype(int)
    classifier = LogisticRegression().fit(attr_onehot, original)
    propensity = classifier.predict_proba(attr_onehot)[:, 1]
    fraction = original.mean()
    iptw = (np.where(is_knockoff, 1 - fraction, fraction)
            / np.where(is_knockoff, 1 - propensity, propensity))
    obs, pred, residual = calibrate_interactions(
        attr_onehot, projected, raw, weights=1 / iptw, is_knockoff=is_knockoff)
    return propensity, iptw, obs, pred, residual


def discover_interactions(attributions, interactions, feature_names, *,
                          target_fdr=0.2, model_type='tree', seed=0) -> pd.DataFrame:
    """Rank all original pairs from one run of mean absolute explanation scores.

    Supply p unique original feature names, a length-2p attribution vector and
    a 2p by 2p interaction matrix. Both axes list originals first, followed by
    their knockoffs in matching order. Diamond uses the upper triangle and
    excludes each feature's pair with its own knockoff.

    The seed sets the random projection for calibration. To match a simulation
    CSV, use its zero-based calibration round as the seed. The returned table
    contains feature_1, feature_2, raw_score, score, q_value and selected,
    sorted by decreasing calibrated score. Filter on selected for discoveries.
    """
    names = np.asarray(feature_names, dtype=object)
    if (names.ndim != 1 or len(names) < 2
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("feature_names must contain at least two unique, nonempty strings.")
    p = len(names)
    attrs = np.asarray(attributions, dtype=float)
    matrix = np.asarray(interactions, dtype=float)
    if attrs.shape != (2 * p,) or matrix.shape != (2 * p, 2 * p):
        raise ValueError(f"Expected attributions of shape ({2*p},) and interactions "
                         f"of shape ({2*p}, {2*p}) for {p} original features.")
    if any(not np.isfinite(a).all() or (a < 0).any() for a in (attrs, matrix)):
        raise ValueError("Attributions and interactions must be finite and nonnegative.")
    if not isinstance(target_fdr, Real) or not 0 <= target_fdr < 1:
        raise ValueError("target_fdr must be in [0, 1).")
    models = ('tree', 'xgboost', 'lightgbm', 'rf', 'fm', 'kan', 'mlp', 'transformer', 'cnn')
    if model_type not in models:
        raise ValueError(f"model_type must be one of {models}.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")

    # Match the lexicographic pair order used by the file-based pipeline.
    i, j = np.triu_indices(2 * p, k=1)
    keep = j - i != p
    i, j = i[keep], j[keep]
    identity = np.eye(2 * p)
    indicators = identity[i] + identity[j]
    raw = matrix[i, j]
    _, _, _, _, scores = _calibrate_pairs(
        indicators * attrs, indicators, raw, j >= p, model_type, np.random.RandomState(seed))

    ranked = list(zip(zip(i.tolist(), j.tolist()), scores))
    selected, _ = model_utils.get_selected_interactions(ranked, p, target_fdr)
    hits = {pair for pair, _ in selected}
    q_values = model_utils.get_q_values(ranked, p)
    rows = [(names[a], names[b], matrix[a, b], score, q_values[a, b], (a, b) in hits)
            for (a, b), score in ranked if b < p]
    columns = ['feature_1', 'feature_2', 'raw_score', 'score', 'q_value', 'selected']
    return pd.DataFrame(rows, columns=columns).sort_values(
        'score', ascending=False, kind='stable', ignore_index=True)


def fdr_control(data_dir: str, target_fdr: float = 0.2) -> None:
    """Recompute CSV results from score JSONs, including when older CSVs exist."""
    data_dir = os.fspath(data_dir)
    # Set output directory and file paths
    output_dir = f'{data_dir}/fdr_control'
    os.makedirs(output_dir, exist_ok=True)
    attributions_df_path = f'{output_dir}/attributions.csv'
    interactions_df_path = f'{output_dir}/interactions.csv'
    fdr_power_df_path = f'{output_dir}/fdr_power.csv'
    
    # Cached CSVs may reflect another calibration, set of runs, or FDR target.
    result_files = sorted(f for f in os.listdir(data_dir) if f.endswith('.json'))
    if not result_files:
        raise ValueError(f"No score JSON files found in {data_dir}")
    else:
        print('Running FDR control')
        attributions_dfs = []
        interactions_dfs = []
        fdr_power_records = []

        # Process data by dataset
        dataset_files = {}
        for result_file in result_files:
            with open(f'{data_dir}/{result_file}', 'r') as file:
                try:
                    data = json.load(file)
                    simulation = 'func_num' in data
                    dataset = f'F{data["func_num"]}' if simulation else data['dataset']
                    key = (dataset, simulation)
                    dataset_files.setdefault(key, []).append((data['seed'], result_file))
                except json.JSONDecodeError:
                    continue

        if not dataset_files:
            raise ValueError(f"No readable score JSON files found in {data_dir}")
        for (dataset, simulation), runs in dataset_files.items():
            # The round seeds the projection. Match it to numeric simulation
            # seeds deterministically, including seeds 10 and above.
            files = [filename for _, filename in sorted(runs)]
            print(f'Processing dataset: {dataset}')
            num_rounds = min(20, len(files)) if simulation else 20
            for round_idx in tqdm(range(num_rounds)):
                # Set seed
                random.seed(round_idx)
                np.random.seed(round_idx)

                # Randomly select 5 files for each round if not simulation else select 1 file
                round_attributions_dfs = []
                round_interactions_dfs = []
                selected_files = random.sample(files, min(5, len(files))) if not simulation else files[round_idx:round_idx+1]

                for result_file in selected_files:
                    # Load data
                    with open(f'{data_dir}/{result_file}', 'r') as file:
                        try:
                            data = json.load(file)
                        except json.JSONDecodeError:
                            continue

                    # Parse data from JSON
                    num_features = np.array(data['attributions']).shape[-1]
                    interactions_df = prepare_interaction_dataframe(data)
                    attributions_df = prepare_attribution_dataframe(data)
                    round_attributions_dfs.append(attributions_df)
                    round_interactions_dfs.append(interactions_df)

                if len(round_attributions_dfs) > 1:
                    round_attributions_df = pd.concat(round_attributions_dfs)
                    round_interactions_df = pd.concat(round_interactions_dfs)
                else:
                    round_attributions_df = pd.DataFrame(round_attributions_dfs[0])
                    round_interactions_df = pd.DataFrame(round_interactions_dfs[0])
                round_attributions_df = round_attributions_df.groupby(['dataset', 'feature']).agg({
                    'name': 'first',
                    'type': 'first',
                    'subtype': 'first',
                    'attribution': 'mean'
                }).reset_index()
                round_interactions_df = round_interactions_df.groupby(['dataset', 'pair']).agg({
                    'name': 'first',
                    'type': 'first',
                    'subtype': 'first',
                    'interaction': 'mean',
                    'pair_onehot': 'first',
                    'attr_onehot': 'mean'
                }).reset_index()

                round_attributions_df['seed'] = round_idx
                round_interactions_df['seed'] = round_idx

                # Prepare data for calibration
                attr_onehot = np.array(round_interactions_df['attr_onehot'].values.tolist())
                pair_onehot = np.array(round_interactions_df['pair_onehot'].values.tolist())
                if any(m for m in ['mlp', 'transformer'] if m in data_dir):
                    model_type = 'mlp'
                elif 'cnn' in data_dir:
                    model_type = 'cnn'
                else:
                    model_type = 'tree'
                propensity, iptw, obs, pred, residual = _calibrate_pairs(
                    attr_onehot, pair_onehot, round_interactions_df['interaction'].to_numpy(),
                    round_interactions_df['type'].eq('Knockoff').to_numpy(), model_type, np.random)
                round_interactions_df['propensity_score'] = propensity
                round_interactions_df['IPTW'] = iptw
                round_interactions_df['obs'] = obs
                round_interactions_df['pred'] = pred
                round_interactions_df['calibrated_interaction'] = residual

                record = {
                    'seed': round_idx,
                    'dataset': dataset,
                    'target_fdr': target_fdr,
                }

                uncalibrated_interactions = [(row['pair'], row['interaction']) for _, row in round_interactions_df.iterrows()]
                calibrated_interactions = [(row['pair'], row['calibrated_interaction']) for _, row in round_interactions_df.iterrows()]
                uncalibrated_interactions_original = [(row['pair'], row['interaction']) for _, row in round_interactions_df.iterrows() if row['type'] == 'Original']
                calibrated_interactions_original = [(row['pair'], row['calibrated_interaction']) for _, row in round_interactions_df.iterrows() if row['type'] == 'Original']

                # Get selected interactions
                # selected_uncalibrated, knockoff_statistics_uncalibrated, threshold_uncalibrated = model_utils.get_selected_interactions_ks(uncalibrated_interactions, num_features // 2, target_fdr)
                # selected_calibrated, knockoff_statistics_calibrated, threshold_calibrated = model_utils.get_selected_interactions_ks(calibrated_interactions, num_features // 2, target_fdr)
                selected_uncalibrated, threshold_uncalibrated = model_utils.get_selected_interactions(uncalibrated_interactions, num_features // 2, target_fdr)
                selected_calibrated, threshold_calibrated = model_utils.get_selected_interactions(calibrated_interactions, num_features // 2, target_fdr)
                true_pairs = [set(pair) for pair in round_interactions_df[round_interactions_df['subtype'] == 'True']['pair']]
                false_pairs = [pair for pair in round_interactions_df[round_interactions_df['subtype'] == 'False']['pair']]

                # Calculate metrics
                if len(true_pairs) > 0:
                    uncalibrated_auc = model_utils.pairwise_interaction_auc(uncalibrated_interactions_original, true_pairs)
                    calibrated_auc = model_utils.pairwise_interaction_auc(calibrated_interactions_original, true_pairs)
                else:
                    uncalibrated_auc = 0
                    calibrated_auc = 0

                uncalibrated_fdr = model_utils.get_interaction_fdp(selected_uncalibrated, true_pairs)
                calibrated_fdr = model_utils.get_interaction_fdp(selected_calibrated, true_pairs)
            
                uncalibrated_power = model_utils.get_interaction_power(selected_uncalibrated, true_pairs)
                calibrated_power = model_utils.get_interaction_power(selected_calibrated, true_pairs)

                uncalibrated_q_values = model_utils.get_q_values(uncalibrated_interactions, num_features // 2)
                calibrated_q_values = model_utils.get_q_values(calibrated_interactions, num_features // 2)

                if calibrated_fdr > target_fdr:
                    print(len(selected_calibrated))
                    print(set([pair for pair, _ in selected_calibrated]).intersection(false_pairs))
                    print('Dataset:', dataset)
                    print(f'Uncalibrated FDR:', uncalibrated_fdr, f'Calibrated FDR:', calibrated_fdr)
                    print(f'Uncalibrated Power:', uncalibrated_power, f'Calibrated Power:', calibrated_power)
                    print('-'*50)

                round_interactions_df['uncalibrated_threshold'] = threshold_uncalibrated
                round_interactions_df['calibrated_threshold'] = threshold_calibrated
                round_interactions_df['uncalibrated_q_values'] = round_interactions_df.apply(lambda row: uncalibrated_q_values[row['pair']], axis=1)
                round_interactions_df['calibrated_q_values'] = round_interactions_df.apply(lambda row: calibrated_q_values[row['pair']], axis=1)
                # round_interactions_df['uncalibrated_knockoff_statistics'] = round_interactions_df.apply(lambda row: knockoff_statistics_uncalibrated[row['pair']] if row['type'] == 'Original' else 0, axis=1)
                # round_interactions_df['calibrated_knockoff_statistics'] = round_interactions_df.apply(lambda row: knockoff_statistics_calibrated[row['pair']] if row['type'] == 'Original' else 0, axis=1)

                record['uncalibrated_auc'] = uncalibrated_auc
                record['uncalibrated_fdr'] = uncalibrated_fdr
                record['uncalibrated_power'] = uncalibrated_power
                record['calibrated_auc'] = calibrated_auc
                record['calibrated_fdr'] = calibrated_fdr
                record['calibrated_power'] = calibrated_power

                fdr_power_records.append(record)
                attributions_dfs.append(round_attributions_df)
                interactions_dfs.append(round_interactions_df)

        attributions_df = pd.concat(attributions_dfs)
        interactions_df = pd.concat(interactions_dfs)
        fdr_power_df = pd.DataFrame(fdr_power_records)
        
        attributions_df.to_csv(attributions_df_path, index=False)
        interactions_df.to_csv(interactions_df_path, index=False)
        fdr_power_df.to_csv(fdr_power_df_path, index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--target_fdr", type=float, default=0.2)
    args = parser.parse_args()
    
    fdr_control(args.data_dir, args.target_fdr)
