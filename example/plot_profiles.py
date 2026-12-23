"""Draw a controlled comparison for the independent, unit-scale F1 inputs."""

import matplotlib.pyplot as plt
import numpy as np


def plot_profiles(rows, predict, *, ylabel="Mean outcome", feature="X1",
                  partners=("X2", "X4"), titles=None):
    """Vary one input at two settings of each partner, averaging over the same rows.

    The F1 features are independent uniform draws on [0, 1]. With other data,
    check the feature ranges and whether the combinations make sense first.
    """
    grid = np.linspace(0.05, 0.95, 41)
    fig, axes = plt.subplots(1, len(partners), figsize=(10.5, 3.7), sharey=True,
                             squeeze=False, layout="constrained")
    if titles is None:
        titles = [f"{feature} with {partner}" for partner in partners]
    for ax, partner, title in zip(axes[0], partners, titles):
        for level, color, style in [(0.2, "#255689", "--"), (0.8, "#AA461D", "-")]:
            # Only the two named columns change. All other inputs keep their values.
            scenario = rows.copy()
            scenario[partner] = level
            means = []
            for value in grid:
                scenario[feature] = value
                means.append(np.mean(predict(scenario)))

            ax.plot(grid, means, color=color, lw=2.7, linestyle=style)
            ax.scatter(grid[-1], means[-1], color=color, s=26, zorder=3)
            ax.annotate(f"{partner} = {level}", (grid[-1], means[-1]),
                        xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=10.5, color=color, weight="bold")
        ax.set_title(title, fontsize=14, weight="bold",
                     color="#182B3B", loc="left", pad=10)
        ax.set(xlim=(0.03, 1.25), xticks=[0.05, 0.35, 0.65, 0.95], xlabel=f"Value of {feature}")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#455B6B", pad=5)
        ax.grid(axis="y", color="#DFE6EB")
    axes[0, 0].set_ylabel(ylabel)
    return fig
