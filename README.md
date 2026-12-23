# Diamond

**Which features work together in a prediction?** Diamond identifies pairs where the effect of one feature depends on the value of another. It ranks feature pairs in tree models and neural networks, then flags discoveries at a false discovery rate (FDR) target you choose.

[Read the paper](https://www.nature.com/articles/s42256-025-01086-8) · [Install](#installation) · [Explore the tutorials](#tutorials) · [Use your own model](#use-your-own-model) · [Run the full experiments](docs/workflows.md)

![Six pairs are selected in an XGBoost model. The prediction rises more steeply with X1 when X2 is high.](docs/interaction-profile.png)

In the [XGBoost walkthrough](example/quickstart.ipynb), Diamond ranks X1 and X2 first. The plot on the right explains why this pair is interesting. Increasing X1 has a much larger effect on the model's prediction when X2 is high. The notebook shows how to make this plot for a pair you choose.

## Tutorials

You can view the worked examples on GitHub or run them locally. Each of the first three notebooks runs independently on a CPU and includes its own data.

| What do you want to do? | Start here |
| --- | --- |
| Run a first analysis and interpret a selected pair | [XGBoost quickstart](example/quickstart.ipynb) · Fit a model, rank pairs, plot their effects and check discoveries against a known benchmark. |
| Analyze your own table | [Tabular data](example/tabular_data.ipynb) · Adapt a CSV workflow, check correlations in the controls and export results with your column names. |
| Reuse a DeepPINK network trained with knockoffs | [DeepPINK and saved scores](example/neural_network.ipynb) · Explain a fitted multilayer perceptron and rerun Diamond without retraining. |
| Evaluate FDR and power across repeated simulations | [Benchmark experiments](example/simulation.ipynb) · Choose a response function, model and explainer. |
| Study which pairs recur across model fits | [Enhancer data](example/real.ipynb) · Combine multiple runs and inspect local explanations. |

## Installation

For the CPU tutorials, download this checkout using **Code → Download ZIP** or open a local clone. From the directory containing this README, run the following commands with Python 3.12 on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r example/requirements.txt
python example/quickstart.py
```

The [quickstart script](example/quickstart.py) prints the selected pairs and saves the full ranking to `output/tutorials/f1_pairs.csv`. The saved example selects 6 of 190 pairs. To explore the analysis step by step, run `python -m jupyterlab example` and open `quickstart.ipynb`.

If XGBoost reports a missing `libomp.dylib` on macOS, install the OpenMP runtime with `brew install libomp`. The benchmark and enhancer notebooks use a [separate training environment](docs/workflows.md#training-environment).

## Use your own model

Diamond compares feature pairs with pairs involving **knockoffs**. These are control features generated from the inputs without using the outcome. They should preserve the dependence structure of the original features. The [tabular tutorial](example/tabular_data.ipynb) shows how to generate and inspect them.

Train on the original features followed by their knockoffs in matching order. A model trained only on the original columns needs to be refitted with these controls. If you already have scores from an augmented model, you can pass them straight to Diamond. You do not need labels identifying the true interactions.

For `p` features, supply the `p` original names, a length-`2p` vector of mean absolute feature attributions and a `2p × 2p` matrix of mean absolute interaction scores. Keep the training order on both axes.

```python
# Run from the repository root with your explanation arrays in memory.
import sys
sys.path.insert(0, "src")
from fdr_control import discover_interactions

pairs = discover_interactions(
    attributions, interactions, feature_names,
    model_type="xgboost", target_fdr=0.20, seed=0,
)
discoveries = pairs.loc[pairs.selected]
```

### Read the output

Each row represents an original feature pair. Diamond adjusts its raw score for the importance of the individual features, then uses the ranking of knockoff pairs to set a cutoff.

| Column | Meaning |
| --- | --- |
| `feature_1`, `feature_2` | Original names from your input table. |
| `raw_score` | Interaction strength from the model explainer. |
| `score` | Calibrated score used to rank pairs within this run. |
| `q_value` | Smallest target at which the pair passes. A value of 1 means no supported target selects it. |
| `selected` | Whether the pair passed at your chosen target. Use this column to report discoveries. |

FDR is the expected fraction of reported pairs that are false, counting an empty result as zero. A target of 0.20 concerns that fraction across repeated analyses. It does not assign an error probability to an individual pair. An empty selection means no pair met the cutoff in this run.

See the [workflow guide](docs/workflows.md) for model and explainer choices, saved score files, calibration details and reproducibility checks.

## Cite Diamond

Chen W, Jiang Y, Noble WS, Lu YY. [Error-controlled non-additive interaction discovery in machine learning models](https://www.nature.com/articles/s42256-025-01086-8). *Nature Machine Intelligence* **7**, 1541–1554 (2025).

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15733825.svg)](https://doi.org/10.5281/zenodo.15733825) · [MIT License](LICENSE)
