"""Plot the training curve and compare tuning runs from results/metrics/*.csv.

python src/plot_curves.py              # curve for the transformer run with the lowest val loss
python src/plot_curves.py --run base   # curve for a specific run
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"


def read_run(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {key: [float(r[key]) for r in rows] for key in rows[0]}


def best_epoch(run):
    return run["val_loss"].index(min(run["val_loss"]))


def tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)


def plot_curve(run, name, out_path):
    epochs = run["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, run["train_loss"], color=BLUE, lw=2, label="train")
    ax1.plot(epochs, run["val_loss"], color=ORANGE, lw=2, label="validation")
    ax1.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")

    ax2.plot(epochs, [100 * a for a in run["val_top1"]], color=BLUE, lw=2, label="top-1")
    ax2.plot(epochs, [100 * a for a in run["val_top3"]], color=ORANGE, lw=2, label="top-3")
    ax2.set(xlabel="epoch", ylabel="accuracy (%)", title="Validation accuracy")

    for ax in (ax1, ax2):
        tidy(ax)
        ax.legend(frameon=False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(f"Training curve ({name})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def model_of(name):
    # run names start with the model for the baselines, e.g. lstm-lr3e-3-wd01
    for prefix in ("lstm", "gru"):
        if name.startswith(prefix + "-"):
            return prefix.upper()
    return "Transformer"


def plot_tuning(runs, out_path):
    # one dot plot per model of each run's best val loss, best run on top
    groups = {}
    for n in runs:
        groups.setdefault(model_of(n), []).append(n)
    order = sorted(groups, key=lambda g: g != "Transformer")
    losses = [min(r["val_loss"]) for r in runs.values()]
    lo, hi = min(losses) - 0.1, max(losses) + 0.12

    fig, axes = plt.subplots(len(order), 1, sharex=True, squeeze=False,
                             figsize=(7, 0.45 * len(runs) + 0.9 * len(order) + 0.6),
                             gridspec_kw={"height_ratios": [len(groups[g]) + 0.6 for g in order]})
    for ax, g in zip(axes[:, 0], order):
        names = sorted(groups[g], key=lambda n: min(runs[n]["val_loss"]), reverse=True)
        for y, n in enumerate(names):
            loss = min(runs[n]["val_loss"])
            color = BLUE if n == names[-1] else GRAY
            ax.plot([lo, loss], [y, y], color=color, lw=1, alpha=0.5)
            ax.scatter(loss, y, color=color, s=60, zorder=3)
            ax.text(loss + 0.015, y, f"{loss:.3f}", va="center", fontsize=9)
        labels = [n if g == "Transformer" else n.removeprefix(g.lower() + "-") for n in names]
        ax.set_yticks(range(len(names)), labels)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(g, loc="left", fontsize=10)
        tidy(ax)
        ax.grid(axis="y", visible=False)

    axes[-1, 0].set_xlim(lo, hi)
    axes[-1, 0].set_xlabel("best validation loss (lower is better)")
    fig.suptitle("Hyperparameter tuning")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None)
    p.add_argument("--metrics-dir", default=str(ROOT / "results" / "metrics"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "figures"))
    args = p.parse_args()

    runs = {}
    for path in sorted(Path(args.metrics_dir).glob("*.csv")):
        run = read_run(path)
        if run:
            runs[path.stem] = run
    # default curve: the best transformer run
    transformer_runs = [n for n in runs if model_of(n) == "Transformer"] or list(runs)
    name = args.run or min(transformer_runs, key=lambda n: min(runs[n]["val_loss"]))

    for n in sorted(runs, key=lambda n: (model_of(n) != "Transformer", min(runs[n]["val_loss"]))):
        r, i = runs[n], best_epoch(runs[n])
        print(f"{n:18s} epoch {int(r['epoch'][i]):2d} | val {r['val_loss'][i]:.4f} | "
              f"top1 {r['val_top1'][i]:.2%} | top3 {r['val_top3'][i]:.2%}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_curve(runs[name], name, out_dir / f"curve_{name}.png")
    plot_tuning(runs, out_dir / "tuning.png")
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
