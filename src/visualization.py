"""Matplotlib figure helpers. Every function returns a Figure; ``save`` writes it to results/figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
LOG_DIR = ROOT / "results" / "experiment_logs"
PALETTE = {"QAOA": "#7b3fe4", "QUBO-Exact": "#2a9d8f", "QUBO-SA": "#e9c46a", "MI-top-k": "#457b9d",
           "RFE": "#e76f51", "Wrapper-Exhaustive": "#264653", "Random": "#9e9e9e",
           "All-pool": "#bdbdbd", "All-30": "#757575"}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    return path


def correlation_heatmap(corr, title="Feature correlation (training set, Pearson r)"):
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"label": "Pearson r"},
                xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7)
    ax.set_title(title)
    return fig


def relevance_ranking(mi, pool=None, top=30):
    mi = mi.sort_values(ascending=True).tail(top)
    colors = ["#7b3fe4" if (pool and f in pool) else "#9aa5b1" for f in mi.index]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(mi.index, mi.values, color=colors)
    ax.set_xlabel("Mutual information with label (nats)")
    ax.set_title("Feature relevance ranking (training set)\npurple = candidate pool for QAOA")
    return fig


def qubo_heatmap(qubo, title="QUBO matrix Q (symmetric, linear terms on diagonal)"):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    names = qubo.names or [str(i) for i in range(qubo.n)]
    sns.heatmap(qubo.Q, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, xticklabels=names,
                yticklabels=names, annot_kws={"size": 7}, cbar_kws={"label": "Q_ij"})
    ax.tick_params(labelsize=7)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(title)
    return fig


def circuit_diagram(gates, n, title="QAOA circuit"):
    """Draw the exact gate list that is simulated (greedy as-soon-as-possible layering)."""
    free = [0] * n
    layers = []
    for g in gates:
        qs = [g[1]] if g[0] in ("H", "RZ", "RX") else [g[1], g[2]]
        lay = max(free[q] for q in qs)
        for q in qs:
            free[q] = lay + 1
        layers.append((lay, g, qs))
    width = max(l for l, _, _ in layers) + 1
    fig, ax = plt.subplots(figsize=(min(26, 0.55 * width + 2), 0.55 * n + 1.5))
    for q in range(n):
        ax.plot([-0.5, width - 0.5], [-q, -q], color="k", lw=0.8, zorder=0)
        ax.text(-0.9, -q, f"q{q}", ha="right", va="center")
    col = {"H": "#f4a261", "RZ": "#2a9d8f", "RX": "#e76f51", "RZZ": "#7b3fe4"}
    for lay, g, qs in layers:
        if len(qs) == 2:
            ax.plot([lay, lay], [-qs[0], -qs[1]], color=col["RZZ"], lw=1.4, zorder=1)
            for q in qs:
                ax.plot(lay, -q, "o", color=col["RZZ"], ms=5, zorder=2)
        else:
            ax.text(lay, -qs[0], g[0], ha="center", va="center", fontsize=7, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.25", fc=col[g[0]], ec="none", alpha=0.9), color="w")
    ax.set_xlim(-1.2, width - 0.3)
    ax.set_ylim(-n + 0.4, 0.8)
    ax.axis("off")
    ax.set_title(title + "  (H = Hadamard, RZ/RZZ = cost layer, RX = mixer; purple links = RZZ)")
    return fig


def convergence_plot(histories, exact_energy, labels=None, title="QAOA convergence"):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, h in enumerate(histories):
        ax.plot(h, lw=1, alpha=0.8, label=(labels[i] if labels else None))
    ax.axhline(exact_energy, color="k", ls="--", lw=1.2, label="exact optimum (enumeration)")
    ax.set_xlabel("Objective evaluations (circuit executions)")
    ax.set_ylabel("Energy expectation <H> (QUBO units)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig


def probability_vs_energy(E, probs, k=None, card=None, title="QAOA output distribution vs exact spectrum"):
    order = np.argsort(E)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    axs[0].scatter(E, probs, s=14, c=("#2a9d8f" if card is None else np.where(card == k, "#2a9d8f", "#9e9e9e")),
                   alpha=0.8)
    axs[0].axhline(1 / len(E), color="r", ls=":", label="uniform 1/2^n")
    axs[0].set_xlabel("QUBO energy of bitstring")
    axs[0].set_ylabel("QAOA probability")
    axs[0].set_title("Probability vs energy (green = cardinality k)")
    axs[0].legend()
    axs[1].plot(np.cumsum(probs[order]), lw=2, color="#7b3fe4", label="QAOA")
    axs[1].plot(np.arange(1, len(E) + 1) / len(E), "r:", label="uniform")
    axs[1].set_xlabel("Bitstring rank (0 = exact optimum)")
    axs[1].set_ylabel("Cumulative probability")
    axs[1].set_title("Cumulative probability by energy rank")
    axs[1].legend()
    fig.suptitle(title)
    return fig


def grouped_bars(df, x, y, hue, title, ylabel, order=None, hue_order=None, ylim=None, err="std"):
    """Mean +/- std (across seeds) grouped bar chart from a long DataFrame."""
    g = df.groupby([x, hue])[y].agg(["mean", "std"]).reset_index()
    xs = order or list(df[x].unique())
    hs = hue_order or list(df[hue].unique())
    w = 0.8 / len(hs)
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(xs) * len(hs) / 2), 4.5))
    for j, hv in enumerate(hs):
        sub = g[g[hue] == hv].set_index(x).reindex(xs)
        ax.bar(np.arange(len(xs)) + j * w - 0.4 + w / 2, sub["mean"], w, yerr=sub["std"].fillna(0),
               capsize=2, label=str(hv), color=PALETTE.get(hv))
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, ncol=2)
    return fig


def stability_heatmap(freq_df, title="Feature selection frequency across splits"):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(freq_df, annot=True, fmt=".1f", cmap="Purples", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "selection frequency"})
    ax.set_title(title)
    ax.set_xlabel("Candidate feature")
    ax.set_ylabel("Method")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return fig
