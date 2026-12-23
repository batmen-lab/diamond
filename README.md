# Diamond

**Diamond finds non-additive feature interactions in machine learning models.** Two features interact when the effect of changing one depends on the value of the other.

For example, in `2X₁ + 1.5X₂`, increasing X₁ by one unit always adds two to the prediction. Add the term `2X₁X₂` and the same change now adds `2 + 2X₂`. Both features matter in either model. Only the second model has an interaction.

Diamond adjusts each pair's score for the importance of its two features. It then compares the scores of original pairs with those of pairs involving **knockoffs**, control features generated to mimic the inputs without using the outcome. You set a target false discovery rate (FDR) and get a list of selected pairs.

[Paper](https://www.nature.com/articles/s42256-025-01086-8) · [CPU examples](#cpu-examples) · [Run from the terminal](#run-from-the-terminal) · [Read the results](#read-the-results) · [Use your own data](#use-your-own-data)

## CPU examples

Start with **[Additive effects](example/additive.ipynb)**. You can read the saved tables and plots on GitHub before installing anything. Then open **[One interaction](example/single_interaction.ipynb)** to see what changes when the same two features begin to interact.

Each notebook independently generates 4,096 samples with 20 features, trains XGBoost on a CPU and computes TreeSHAP scores on held-out samples. You can skip Conda, xLearn and `data.zip` for these examples.

### Install and open JupyterLab

Use Python 3.12. The commands below are for macOS or Linux. If you already have this version of Diamond, start at the virtual environment step in the repository root.

```bash
git clone --branch improve-calibration-examples https://github.com/batmen-lab/diamond.git
cd diamond

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r example/requirements.txt
python -m jupyterlab example
```

Open `additive.ipynb` and choose **Restart Kernel and Run All Cells**. For [terminal use](#run-from-the-terminal), skip the last command.

If XGBoost reports a missing `libomp.dylib` on macOS, install the OpenMP runtime with `brew install libomp` and restart the kernel.

### What to look for

In the first additive run, X₁ and X₂ have the largest raw pair score even though their effects add. Diamond estimates how large a score to expect given the importance of each feature. For this pair, the score on the log scale (4.582) falls just below its fitted baseline (4.686), so its ranking score is zero.

![In the first additive run, the 15 highest raw scores for original pairs exceed those for knockoff pairs. After calibration, the knockoff pairs lead the ranking.](docs/additive-rankings.png)

Each panel ranks original and knockoff pairs separately. The vertical scales differ. In this run, applying the selection rule directly to raw scores reports 18 false pairs. After calibration, Diamond reports none.

The [second notebook](example/single_interaction.ipynb) adds `cX₁X₂` to the same additive response and refits the model at each strength. Here are the saved results for seeds 0–4 at a target FDR of 0.20.

| Strength `c` | Runs reporting (X₁, X₂) | Total false pairs | Power |
| ---: | ---: | ---: | ---: |
| 0 | 0 of 5 | 0 | — |
| 0.5 | 0 of 5 | 0 | 0% |
| 1 | 2 of 5 | 0 | 40% |
| 2 | 5 of 5 | 0 | 100% |

Power is undefined at `c = 0` because there is no true pair to recover. These five runs illustrate one simulation setting. To see how sensitive the results are to the sample, change `seeds` to `range(20)` and rerun the notebook.

## Run from the terminal

The notebooks use temporary directories. To keep the scores, run this example from the repository root with `.venv` active. It fits the strong interaction from the second notebook and prints the selected pairs. Repeating the example replaces its files under `output/demo/xgboost/`.

```bash
PYTHONPATH=src:example python - <<'PY'
from pathlib import Path
import pandas as pd
from fdr_control import fdr_control
from tree_example import sample, main_effects, tree_scores, save_scores

folder = Path("output/demo/xgboost")
x, knockoffs = sample(seed=0)
y = main_effects(x) + 2 * x[:, 0] * x[:, 1]
attrs, scores = tree_scores(x, knockoffs, y, seed=0)
save_scores(folder, 0, attrs, scores, true_pairs=[(0, 1)])
fdr_control(folder, target_fdr=0.20)

pairs = pd.read_csv(folder / "fdr_control/interactions.csv", float_precision="round_trip")
selected = pairs[
    (pairs["type"] == "Original")
    & (pairs["calibrated_interaction"] >= pairs["calibrated_threshold"])
]
print(selected["name"].tolist())
PY
```

With the [tested versions](example/requirements.txt), the last line prints `['X1 - X2']`. An empty list means no pair passed the cutoff. The indices `(0, 1)` record the known interaction for evaluation. Diamond fits the calibration without using those labels.

### Change the FDR target without retraining

You can reuse the demo's `seed0.json` or point `--data_dir` to a directory of score JSON files from [sim.py](src/sim.py) or [real.py](src/real.py). Keep the model-specific directory name because Diamond uses it to choose the projection dimension.

```bash
python src/fdr_control.py --data_dir output/demo/xgboost --target_fdr 0.05
```

**Save earlier CSVs before comparing targets.** Each call replaces the three CSVs in the directory's `fdr_control/` subfolder and leaves the JSON inputs unchanged.

## Read the results

| File | What it tells you |
| --- | --- |
| `interactions.csv` | Use the filter above to find selected pairs. For each pair, `interaction` is the raw score, `obs` is its log transform, `pred` is the baseline on that scale and `calibrated_interaction` is the ranking score. |
| `attributions.csv` | How important each original feature and its knockoff were to the fitted model. |
| `fdr_power.csv` | The requested `target_fdr` and evaluation metrics for each round. Plots use this target or fall back to 0.20 for older files without the column. |

**False discovery rate.** In simulations, `calibrated_fdr` stores one run's false discovery proportion, the fraction of reported pairs that are false. An empty result counts as zero. Average this column across runs of the same setting to estimate FDR. The target of 0.20 concerns this average, so individual runs can exceed it.

**Power.** `calibrated_power` is the fraction of true pairs recovered. When there are no true pairs, the CSV stores zero as a placeholder. On real data with incomplete labels, both metrics measure agreement with available annotations and cannot establish the actual FDR or power.

<details>
<summary>How files map to calibration rounds</summary>

The CSV column `seed` is the zero-based calibration round. For each simulated response, Diamond sorts JSON files by numeric seed and uses up to 20 files, one per round. For a real dataset, it runs 20 rounds, each averaging scores from up to five files sampled from the directory. Keep different model configurations and responses in separate folders when reusing the demo helper.

</details>

## Use your own data

For a new tabular dataset, follow the structure in [real.py](src/real.py). The [tree example](example/tree_example.py) shows the smaller set of steps needed to generate scores for a simulation.

1. **Generate knockoffs suited to your features.** The CPU tutorials use independent draws because the simulated features are independent and their distribution is known. Correlated features need a generator that respects their dependence. The `permutation` option in `sim.py` deliberately reorders whole columns to produce invalid knockoffs for a negative control.
2. **Train and explain the augmented model.** Put the original features first, followed by their knockoffs in matching order. For `p` original features, compute a length-`2p` vector of mean absolute attributions and a `2p × 2p` matrix of mean absolute interaction scores.
3. **Save one JSON file per run.** Follow [real.py](src/real.py) for real data or [the example writer](example/tree_example.py) for simulations. Use zero-based pair indices. The `dataset` field identifies a real dataset and `func_num` identifies a simulated response. Supply only the appropriate field, replace the demo's feature names and labels, then [run calibration](#change-the-fdr-target-without-retraining).

### Full training notebooks

[Simulation](example/simulation.ipynb) starts with the paper's F1 benchmark, a multilayer perceptron and Expected Hessian scores. [Real data](example/real.ipynb) starts with the enhancer dataset. Both use the [Linux and CUDA environment](environment.yml). The default neural network simulation requests a GPU.

From the repository root in a fresh shell, run the following commands. The archive contains the enhancer and mortality data.

```bash
conda env create -f environment.yml
conda activate diamond
unzip data.zip
```

Follow the [xLearn source installation instructions](https://github.com/aksnzhy/xlearn) in the `diamond` environment. In Jupyter, select that environment as the kernel and run the notebooks from `example/` so their relative paths resolve.

## How calibration and selection work

[Diamond's calibration](src/fdr_control.py) fits a weighted generalized additive model to all pairs in a round. Along with individual attributions and projected pair indicators, it uses the **smaller of the two attributions**. This predictor can be large only when both features are important, so the model can learn a higher baseline for those pairs.

Diamond divides each raw pair score by the mean score across pairs and the smaller attribution by the mean attribution across features. It applies `log1p` to both ratios and fits six spline basis functions per term with pyGAM's default smoothing penalty.

The ranking score is `max(0, obs - pred)`. Diamond doubles this value once for a pair containing one or two knockoffs, an empirical adjustment that gives controls more weight near the top of the ranking.

The [selection rule](src/models/model_utils.py) scans scores from highest to lowest, counting ties together. At each cutoff it takes the absolute difference between the counts of pairs with one and two knockoffs and divides by the number of original pairs, using one if that count is zero. It stops at the first cutoff where the ratio exceeds the target and reports the original pairs above it. A single qualifying original pair is retained.

For comparisons with the [earlier implementation at ea807f3](https://github.com/batmen-lab/diamond/tree/ea807f39cdcfc95c6f039be46f16c7e02d009ca3), the knockoff counting formula and default target of 0.20 are unchanged. The calibration, ranking scores and handling of single discoveries differ. Run the regression tests with `python -m unittest discover -s tests -v` from the repository root.

## Citation and license

Chen W, Jiang Y, Noble WS, Lu YY. [Error-controlled non-additive interaction discovery in machine learning models](https://www.nature.com/articles/s42256-025-01086-8). *Nature Machine Intelligence* **7**, 1541–1554 (2025).

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15733825.svg)](https://doi.org/10.5281/zenodo.15733825) · [MIT License](LICENSE)
