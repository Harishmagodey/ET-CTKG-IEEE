import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
})

METRICS = ["Hits@1", "Hits@3", "MRR", "F1"]

def parse_mean_std(val):
    parts = val.split("±")
    return float(parts[0].strip()), float(parts[1].strip()) if len(parts) > 1 else 0.0

def load_seed_stats(csv_path):
    by_seed = defaultdict(lambda: defaultdict(list))
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["Seed"])
            for m in METRICS:
                by_seed[seed][m].append(float(row[m]))
    stats = {}
    for m in METRICS:
        seed_means = [np.mean(by_seed[s][m]) for s in sorted(by_seed)]
        stats[m] = (float(np.mean(seed_means)), float(np.std(seed_means)))
    return stats

def plot_model_comparison():
    models = {
        "Markov Chain": load_seed_stats("MarkovChain_TestResults.csv"),
        "TransE": load_seed_stats("TransE_TestResults.csv"),
        "GAT/R-GCN": load_seed_stats("GAT_RGCN_TestResults.csv"),
        "Temporal GNN": load_seed_stats("TemporalGNN_TestResults.csv"),
        "GRU-Sequence": load_seed_stats("GRU_TestResults.csv"),
        "ET-CTKG (Ours)": load_seed_stats("ET_CTKG_TestResults.csv"),
    }

    names = list(models.keys())
    x = np.arange(len(METRICS))
    width = 0.13
    colors = ["#7f8c8d", "#5dade2", "#48c9b0", "#f5b041", "#af7ac5", "#1f4e78"]

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (name, color) in enumerate(zip(names, colors)):
        means = [models[name][m][0] for m in METRICS]
        stds = [models[name][m][1] for m in METRICS]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=2.5,
                      label=name, color=color, edgecolor="black", linewidth=0.5,
                      error_kw={"elinewidth": 0.8})
        if name == "ET-CTKG (Ours)":
            for b, std in zip(bars, stds):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + std + 0.012,
                        f"{b.get_height():.3f}", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color="#1f4e78")

    ax.set_ylabel("Score (Mean ± Std across 5 Seeds)")
    ax.set_title("Next-TTP Prediction Performance Comparison on Temporal Test Split")
    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)
    ax.set_ylim(0, 0.94)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=3, loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_model_comparison.png", dpi=300)
    fig.savefig(OUT_DIR / "fig1_model_comparison.pdf")
    plt.close(fig)

def plot_ablation():
    variants, data = [], {m: [] for m in METRICS}
    with open("Ablation_Results.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            variants.append(row["Variant"].replace("Dependency Graph (ADG)", "ADG"))
            for m in METRICS:
                data[m].append(parse_mean_std(row[m]))

    x = np.arange(len(variants))
    width = 0.19
    colors = ["#1f4e78", "#2e86c1", "#48c9b0", "#e67e22"]

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for i, (m, color) in enumerate(zip(METRICS, colors)):
        means = [v[0] for v in data[m]]
        stds = [v[1] for v in data[m]]
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2.5,
               label=m, color=color, edgecolor="black", linewidth=0.5,
               error_kw={"elinewidth": 0.8})

    ax.set_ylabel("Score (Mean ± Std)")
    ax.set_title("Ablation Study of ET-CTKG Components")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ablation_study.png", dpi=300)
    fig.savefig(OUT_DIR / "fig2_ablation_study.pdf")
    plt.close(fig)

def plot_sensitivity():
    dims, thresholds, grid = [], [], {}
    with open("Sensitivity_Results.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d, t = int(row["HiddenDim"]), float(row["PruneThreshold"])
            if d not in dims:
                dims.append(d)
            if t not in thresholds:
                thresholds.append(t)
            grid[(d, t)] = parse_mean_std(row["MRR"])[0]

    matrix = np.array([[grid[(d, t)] for t in thresholds] for d in dims])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto",
                   vmin=matrix.min() - 0.01, vmax=matrix.max() + 0.01)

    for i in range(len(dims)):
        for j in range(len(thresholds)):
            val = matrix[i, j]
            txt_color = "white" if val > (matrix.min() + matrix.max()) / 2 else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center",
                    color=txt_color, fontweight="bold", fontsize=9)

    ax.set_xticks(np.arange(len(thresholds)))
    ax.set_xticklabels([f"{t:.2f}" for t in thresholds])
    ax.set_yticks(np.arange(len(dims)))
    ax.set_yticklabels([str(d) for d in dims])
    ax.set_xlabel("ADG Edge Pruning Threshold (τ)")
    ax.set_ylabel("Hidden Embedding Dimension (d)")
    ax.set_title("ET-CTKG Hyperparameter Sensitivity (Mean MRR)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("MRR")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_sensitivity_heatmap.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3_sensitivity_heatmap.pdf")
    plt.close(fig)

if __name__ == "__main__":
    plot_model_comparison()
    plot_ablation()
    plot_sensitivity()
    print("Saved 300-DPI PNG and PDF figures to ./figures/")