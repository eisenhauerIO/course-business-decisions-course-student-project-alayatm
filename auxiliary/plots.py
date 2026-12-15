"""Figures for the replication notebook."""

import matplotlib.pyplot as plt


def plot_screen(res, title="", ax=None, color="#c0392b"):
    """Coefficient plot in the style of the paper's screen figures."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    pos = range(len(res))
    ax.plot(pos, res["beta"], color=color, label="Coefficient")
    ax.errorbar(
        pos,
        res["beta"],
        yerr=[res["beta"] - res["ci_low"], res["ci_high"] - res["beta"]],
        fmt="none",
        ecolor=color,
        capsize=4,
        linestyle="--",
        label="95% CI",
    )
    ax.axhline(0, color="black", linestyle=":", linewidth=1)
    ax.set_xticks(list(pos))
    ax.set_xticklabels(res["bin"], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-0.2, 0.2)
    ax.set_xlabel("Bid-gap interval")
    ax.set_ylabel("Effect of including the lowest bidder")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
    return ax
