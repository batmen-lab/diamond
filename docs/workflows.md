# Working with Diamond

Use the [CPU quickstart](../example/quickstart.ipynb) for one fitted model. The [simulation](../example/simulation.ipynb) and [enhancer](../example/real.ipynb) notebooks cover repeated training and score aggregation.

## Choose a model and explainer

| Inputs you have | How to obtain the two score arrays | Example |
| --- | --- | --- |
| A fitted XGBoost regressor or binary classifier and held-out rows | [`tree_scores`](../example/quickstart.py) uses TreeSHAP and drops the bias row and column. | [Tree walkthrough](../example/quickstart.ipynb) |
| A fitted DeepPINK multilayer perceptron | `global_feature_interactions()` derives global scores from the network weights. | [Neural network](../example/neural_network.ipynb) |
| A neural network and an explanation dataset | `eg` uses Expected Gradients and Expected Hessians. `ig` uses integrated gradients and Hessians. | [Training script](../src/sim.py) |
| A new table of numeric predictors and a response | Generate knockoffs, fit the augmented model, then explain its predictions. | [Tabular data](../example/tabular_data.ipynb) |

For a different explainer, average the absolute values of its local attributions and pair scores over samples. Use the same output and reference population for both arrays. For `p` inputs, use the feature order `X1, …, Xp, K1, …, Kp` on each axis. `Ki` is the matched control for `Xi`. Diamond reads the upper triangle, skips the diagonal and excludes pairs of a feature with its own control.

The [score interface](../src/fdr_control.py) accepts original column names as unique, nonempty strings. Choose `model_type` to match the model family. For a tree model use `tree`, `xgboost`, `lightgbm` or `rf`. Other options are `mlp`, `cnn`, `transformer`, `fm` and `kan`. This argument selects a projection size during calibration. It does not fit a model or run an explainer.

### Choose controls for your inputs

The quickstart samples independent copies because its features are independent and their distributions are known. For correlated inputs, choose a generator that preserves the joint distribution when an original feature and its control are exchanged. The [conditional generator](../src/knockoffs/gen_Knockoffsdiag.py) used in the tabular example is an approximation. Inspect how well it preserves marginal distributions and dependence before interpreting results.

The full training scripts offer `knockoffsdiag`, `deepknockoffs`, `knockoffgan` and `vaeknockoff`. The simulation options `self` and `permutation` are negative controls. They reuse original columns and should not be used for discovery.

## Training environment

The [Conda specification](../environment.yml) includes Linux and CUDA packages. The default neural network simulation uses a GPU. Open a fresh shell from the repository root and create the environment.

```bash
conda env create -f environment.yml
conda activate diamond
unzip data.zip
```

The archive supplies the enhancer and mortality datasets. Install [xLearn from source](https://github.com/aksnzhy/xlearn) in the environment. Both full training scripts import it at startup. Open the notebooks with the `diamond` kernel and run them from the `example/` directory. The scripts resolve `../src`, `../output` and `../data` relative to that directory.

- [Simulation](../example/simulation.ipynb) uses the ten [benchmark functions](../src/simulation/gen_Y.py). Set `func_num` to choose one and `seeds` to specify repeated fits. Some functions contain groups of three or more features. Evaluation counts each distinct pair within a group once.
- [Real data](../example/real.ipynb) starts with enhancer classification. It also supports `mortality`, `diabetes` and `cal_housing`. Local arrays for seed 1 can include individual observations. Keep them private when appropriate.

## Reuse saved results

For one model, see the [neural network tutorial](../example/neural_network.ipynb) for a compact NumPy archive that contains only feature names and scores. To reproduce a ranking, reuse the model type, order of features and calibration seed. The target can be changed without refitting the model.

For a directory of JSON files produced by [sim.py](../src/sim.py) or [real.py](../src/real.py), use the batch command below from the repository root. Replace the directory with your score directory. Keep the model-specific name because the batch script uses it to choose a projection size.

```bash
python src/fdr_control.py --data_dir output/simulation/mlp_knockoffsdiag_eg --target_fdr 0.20
```

Each call replaces three CSVs in the score directory's `fdr_control/` subfolder and leaves the JSON inputs unchanged. Copy previous CSVs elsewhere first to compare targets or versions.

| File | Contents |
| --- | --- |
| `attributions.csv` | Per-feature importances for original and knockoff columns. |
| `interactions.csv` | Original and control pairs. `interaction` is the raw score, `obs` is its log transform and `pred` is the fitted baseline. Report rows with `type == "Original"` and `calibrated_interaction >= calibrated_threshold`. |
| `fdr_power.csv` | FDR target and evaluation metrics for each round. The plotting code uses `target_fdr` for reference lines and defaults to 0.20 for older files without that column. |

The batch CSV column `seed` identifies a zero-based calibration round. For each simulation response, the script sorts files by numeric seed and uses up to 20 files, one per round. For each real dataset, it runs 20 rounds and averages scores from up to five files per round. Multiple rounds can include the same fits.

With known simulation truth, `calibrated_fdr` is one round's false discovery proportion. Empty selections count as zero. Its mean across independent runs of the same setting estimates FDR. `calibrated_power` is the fraction of true pairs recovered. If there are no true pairs, power is undefined and the CSV uses a zero placeholder. For datasets with incomplete annotations, the metrics only measure agreement with those annotations.

## Calibration and selection

Diamond fits a weighted generalized additive model to all eligible original and control pairs. The predictors include individual feature attributions, projected pair indicators and the smaller of the two attributions. The last predictor can be large only when both features are important.

The regression applies `log1p` to the raw pair score divided by the mean score across pairs and to the smaller attribution divided by the mean attribution across features. It uses six spline basis functions per term and pyGAM's default smoothing penalty. The ranking score is the positive part of the difference between the transformed pair score and its fitted baseline. Diamond doubles this value once for a pair containing one or two knockoffs. This empirical adjustment gives controls more weight near the top of the ranking.

The [selection rule](../src/models/model_utils.py) scans scores from highest to lowest, counting ties together. At each cutoff it takes the absolute difference between the counts of pairs with one and two knockoffs and divides by the number of original pairs, using one if the denominator is zero. The scan stops when the ratio exceeds the target. Diamond reports the original pairs that passed before this point, including a single qualifying pair.

For reproducibility, the [earlier implementation](https://github.com/batmen-lab/diamond/tree/ea807f39cdcfc95c6f039be46f16c7e02d009ca3) remains available. This version updates calibration and ranking, retains single discoveries and uses the requested seed for per-column residual shuffling in the conditional generator. Regenerating knockoffs can produce different inputs from older runs.

## Checks

From the repository root with the [CPU dependencies](../example/requirements.txt) installed, run `python -m unittest discover -s tests -v`. The tests compare the array and batch interfaces, verify seeded knockoff generation and check calibration, cutoff ties and reporting.
