"""Plot the training curve and compare tuning runs from results/metrics/*.csv.

python src/plot_curves.py              # curve for the run with the lowest val loss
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


def plot_tuning(runs, best, out_path):
    # dot plot of each run's best val loss, best run on top
    names = sorted(runs, key=lambda n: min(runs[n]["val_loss"]), reverse=True)
    losses = [min(runs[n]["val_loss"]) for n in names]

    fig, ax = plt.subplots(figsize=(7, 0.5 * len(names) + 1.2))
    for y, (n, loss) in enumerate(zip(names, losses)):
        color = BLUE if n == best else GRAY
        ax.plot([min(losses) - 0.1, loss], [y, y], color=color, lw=1, alpha=0.5)
        ax.scatter(loss, y, color=color, s=60, zorder=3)
        ax.text(loss + 0.015, y, f"{loss:.3f}", va="center", fontsize=9)

    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(min(losses) - 0.1, max(losses) + 0.12)
    ax.set(xlabel="best validation loss (lower is better)", title="Hyperparameter tuning")
    tidy(ax)
    ax.grid(axis="y", visible=False)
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
    best = min(runs, key=lambda n: min(runs[n]["val_loss"]))
    name = args.run or best

    for n in sorted(runs, key=lambda n: min(runs[n]["val_loss"])):
        r, i = runs[n], best_epoch(runs[n])
        print(f"{n:14s} epoch {int(r['epoch'][i]):2d} | val {r['val_loss'][i]:.4f} | "
              f"top1 {r['val_top1'][i]:.2%} | top3 {r['val_top3'][i]:.2%}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_curve(runs[name], name, out_dir / f"curve_{name}.png")
    plot_tuning(runs, best, out_dir / "tuning.png")
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
