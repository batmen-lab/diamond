# Diamond

Diamond finds **feature interactions** in machine learning models. A feature is an input column. Two features interact when the effect of changing one depends on the value of the other.

Start with the [guided example](example/quickstart.ipynb). You can follow the saved results on GitHub, [run it locally](#installation) or [choose a tutorial for your own data](#tutorials).

## What does an interaction look like?

Imagine increasing one input, X1. Would the outcome change by the same amount if a second input were low or high?

We can check this with a simulation. We generate 20 input columns, each ranging from 0 to 1. A formula called [F1](src/simulation/gen_Y.py) uses nine of them to calculate the outcome. Because we know the formula, we know which features interact **before training a model**. This is our ground truth.

- **X1 and X2 interact.** The formula multiplies them together. Increasing X1 has a larger effect when X2 is high.
- **X1 and X4 act separately.** X4 shifts the outcome up or down. It leaves the effect of increasing X1 unchanged.

The figure shows what the formula produces. **Compare how much the two lines rise** in each panel as X1 increases from 0.05 to 0.95. Each point averages over the same 512 rows for the other inputs.

![On the left, the line for high X2 rises much more than the line for low X2. On the right, the lines for high and low X4 rise by equal amounts.](docs/interaction-profile.png)

On the left, the outcome rises by about **0.22** when X2 is low and **1.27** when X2 is high. On the right, both lines rise by **0.73**. The gap between the parallel lines shows why a feature can matter on its own without interacting with X1.

**Can Diamond find the interaction without seeing the formula?** We'll train a model on the simulated data and give Diamond scores that describe the model's predictions. We'll use the answer key only to check the results.

## Installation

Download the repository using **Code → Download ZIP** and extract it, or use a local checkout. Open a terminal in the directory containing this README. On macOS or Linux with Python 3.12, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r example/requirements.txt
```

The CPU tutorials need no GPU or separate data download. If XGBoost reports a missing `libomp.dylib` on macOS, install the OpenMP runtime with `brew install libomp`.

## Run your first analysis

Start JupyterLab from the same terminal.

```bash
python -m jupyterlab example
```

Open **`quickstart.ipynb`** and press **Shift + Enter** to run each cell in order. The notebook takes you through five steps.

1. **Generate the data.** Create 5,000 rows and check the two known examples above.
2. **Add controls.** A *knockoff* is a control feature generated without using the outcome. Append one matched control for each of the 20 features.
3. **Train and explain a model.** Fit a tree model with XGBoost. Use TreeSHAP to measure how much each feature and each pair contributes to predictions on the 512 rows set aside for evaluation.
4. **Select pairs.** Diamond adjusts the scores for individual feature importance. It compares original pairs with pairs involving controls to choose a cutoff at your target false discovery rate (FDR).
5. **Check and save the results.** Compare the selections with the answer key and export the full table.

Prefer the terminal? Run `python example/quickstart.py` from the same directory. Both routes write all 190 original pairs to `output/tutorials/f1_pairs.csv`. Rerunning replaces this file.

## Check your results

Start with the two pairs from the figure. In the saved run at a target FDR of 0.20, Diamond made the following decisions.

| Pair | Interacts in the formula? | Selected by Diamond? |
| --- | --- | --- |
| X1 and X2 | Yes | Yes |
| X1 and X4 | No | No |

In the notebook, compare the fitted model's curves with the formula above. Then check all 190 pairs. This run recovered **6 of 11** known interactions and missed 5. None of the other 179 pairs was selected.

This is one simulation. FDR is the expected fraction of reported pairs that are false, counting an empty selection as zero. The [benchmark notebook](example/simulation.ipynb) shows how to estimate it across repeated runs.

## Read the output

Open the CSV and filter **`selected` to `True`** for the discovery list. The file also contains every unselected pair so you can inspect the full ranking.

| Column | How to use it |
| --- | --- |
| `feature_1`, `feature_2` | Identify the original input columns. |
| `raw_score` | Inspect the pair's importance from the model explainer. |
| `score` | Compare the adjusted scores of pairs within this run. |
| `q_value` | Find the smallest target at which the pair qualifies. A value of 1 means no supported target selects it. |
| `selected` | Check whether the pair passed at the target you chose. |

A high rank alone does not establish an interaction. If every row has `selected=False`, report that no pair met the cutoff.

## Tutorials

| What would you like to do next? | Follow this example |
| --- | --- |
| Try your own CSV without knowing the true interactions | [Tabular data](example/tabular_data.ipynb) · Choose an outcome, check the controls for correlated inputs and export selected pairs. |
| Reuse a neural network or saved explanation scores | [DeepPINK](example/neural_network.ipynb) · Run the same F1 exercise with a neural network, save the scores and reload them without retraining. |
| Estimate FDR and power across simulations | [Benchmark experiments](example/simulation.ipynb) · Repeat the analysis and count recovered, missed and falsely reported pairs. |
| Explore how often a pair recurs across model fits | [Enhancer data](example/real.ipynb) · Combine runs and interpret selection frequencies. |

The tabular and DeepPINK tutorials use the CPU setup above. The two full experiments use the [training environment](docs/workflows.md#training-environment).

## Use your own model

You can use Diamond without knowing the true interactions. If your model was trained only on original inputs, first refit it with the matched knockoffs. Keep originals first and controls in the same order. The [tabular tutorial](example/tabular_data.ipynb) shows this step.

If you already have scores, use the [Python interface](src/fdr_control.py). You can try the call below directly after step 3 of the quickstart. For your own model, replace `X.columns` with the original feature names and supply your two score arrays in training order. For 20 features and 20 controls, `attrs` contains 40 feature scores and `interaction_scores` is a 40 × 40 matrix.

```python
pairs = discover_interactions(
    attrs, interaction_scores, X.columns,
    model_type="xgboost", target_fdr=0.20, seed=0,
)
discoveries = pairs.loc[pairs.selected]
```

See the [workflow guide](docs/workflows.md) for model and explainer choices, calibration details and working with saved files.

## Cite Diamond

Chen W, Jiang Y, Noble WS, Lu YY. [Error-controlled non-additive interaction discovery in machine learning models](https://www.nature.com/articles/s42256-025-01086-8). *Nature Machine Intelligence* **7**, 1541–1554 (2025).

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15733825.svg)](https://doi.org/10.5281/zenodo.15733825) · [MIT License](LICENSE)
