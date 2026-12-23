[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15733825.svg)](https://doi.org/10.5281/zenodo.15733825)

# Diamond

Diamond identifies non-additive interactions in fitted models. Two features can both be important even when their effects simply add. Diamond estimates how much of a pair's score can be explained by individual feature importance, then compares the remaining scores with those of pairs involving knockoffs to select interactions at a target false discovery rate (FDR).

## CPU examples

Start with either notebook. Both generate their own data, train XGBoost models and compute TreeSHAP scores on held-out rows. They run independently without a GPU or the data archive.

| Notebook | What to look for |
| --- | --- |
| [Additive effects](example/additive.ipynb) | Compare raw and calibrated rankings when six features affect the outcome but no pair interacts. Count false discoveries in each run. |
| [One interaction](example/single_interaction.ipynb) | Add a product of two features, vary its coefficient, and measure how often the pair is recovered alongside empirical FDR. |

From the repository root, use Python 3.12 and the [tested package versions](example/requirements.txt). On macOS, XGBoost may also need the OpenMP runtime (`brew install libomp`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r example/requirements.txt
python -m jupyterlab example
```

Open a notebook and choose **Restart Kernel and Run All Cells**. The examples use five seeds to keep the runtime short. They illustrate how to measure FDR and power in a known simulation. The observed rates can change with the distribution, knockoffs, model and sample size.

To run the regression tests from the repository root, use `python -m unittest discover -s tests -v`.

## Calibration and selection

[Calibration](src/fdr_control.py) fits a weighted generalized additive model to the scores from each run. Relative to [the earlier implementation at ea807f3](https://github.com/batmen-lab/diamond/tree/ea807f39cdcfc95c6f039be46f16c7e02d009ca3), this version makes the following changes.

- **Estimate a baseline for two important features.** In addition to the individual attributions and projected pair indicators, the regression uses the smaller of the two attributions. That value can be large only when both features are important. Diamond divides the raw score by the mean score across all pairs and the smaller attribution by the mean attribution across all original and knockoff features. It applies `log1p` to both ratios and fits the regression with six spline basis functions per term and the default pyGAM smoothing penalty.
- **Rank excess scores.** For an original pair the score is the positive part of the difference between the transformed score and its fitted baseline. For a pair with one or two knockoffs, this residual is multiplied by two once. This empirical adjustment gives more weight to knockoff pairs in the upper tail of the ranking.
- **Report a single qualifying pair.** The [selection rule](src/models/model_utils.py) keeps every original pair passing the cutoff, including when only one qualifies. The knockoff counting formula and the default target of 0.20 are unchanged.

### Reuse existing scores

If you already have the run JSON files from `src/sim.py` or `src/real.py`, you can rerun calibration without retraining. Pass the directory containing the JSON files, keeping the model-specific directory name used by the training script.

```bash
python src/fdr_control.py --data_dir output/simulation/mlp_knockoffsdiag_eg --target_fdr 0.20
```

Each call **replaces** `attributions.csv`, `interactions.csv` and `fdr_power.csv` in the directory's `fdr_control/` subfolder. Copy earlier CSVs elsewhere first if you want to compare versions. The source JSON files are unchanged. The full notebooks read the target from `fdr_power.csv` when drawing reference lines. For older files without this column, they use 0.20. For each simulation response, the first 20 files in numeric seed order are used, or all files if fewer are available. The CSV column `seed` identifies the zero-based calibration round.

In `interactions.csv`, `interaction` is the raw score, `obs` and `pred` are on the transformed scale, and `calibrated_interaction` is the final ranking score. Reported pairs have `type == "Original"` and `calibrated_interaction >= calibrated_threshold`. In simulations with known truth, `calibrated_fdr` in `fdr_power.csv` is the false discovery proportion for one run. Its mean across runs estimates FDR.

## Full model examples

The [simulation](example/simulation.ipynb) and [real-data](example/real.ipynb) notebooks use the broader training environment. The supplied [Conda file](environment.yml) includes Linux and CUDA dependencies. From the repository root, create the environment and extract the sample data.

```bash
conda env create -f environment.yml
conda activate diamond
unzip data.zip
```

Install [xLearn from source](https://github.com/aksnzhy/xlearn) in this environment. Open the notebooks in `example/` with the `diamond` environment and run them from that directory. The extracted `data/` directory should sit beside `src/`.

The `permutation` option in `src/sim.py` deliberately reorders whole feature columns. It reuses the original features as invalid knockoffs for a negative control. Use a knockoff generator appropriate for the feature distribution when estimating FDR.

## Citation

Chen W, Jiang Y, Noble WS, Lu YY. [Error-controlled non-additive interaction discovery in machine learning models](https://www.nature.com/articles/s42256-025-01086-8). *Nature Machine Intelligence* **7**, 1541–1554 (2025).

## License

[MIT License](LICENSE)
