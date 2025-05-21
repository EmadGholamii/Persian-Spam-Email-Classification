"""Rebuild comparison charts from original notebook logs and metrics."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = ("#2563eb", "#0f766e", "#d97706", "#7c3aed", "#be185d", "#475569")


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(fig, filename):
    fig.savefig(RESULTS / "figures" / filename, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def accuracy_comparison(metrics):
    items = [("rnn_baseline", "RNN baseline"), ("lstm_baseline", "LSTM baseline"),
             ("dropout_0p5", "LSTM (dropout 0.5)"), ("bilstm", "BiLSTM"),
             ("cnn_lstm_1", "CNN-LSTM / 1 conv"), ("cnn_lstm_2", "CNN-LSTM / 2 conv"),
             ("cnn_lstm_3", "CNN-LSTM / 3 conv")]
    fig, ax = plt.subplots(figsize=(9, 5.7))
    values = [float(metrics[run]["accuracy"]) for run, _ in items]
    bars = ax.barh([label for _, label in items], values, height=0.63,
                   color=[COLORS[i % len(COLORS)] for i in range(len(values))])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.08), xlabel="Historical test accuracy")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, values):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{100 * v:.1f}%", va="center")
    fig.suptitle("Architecture comparison", fontweight="bold", fontsize=15)
    fig.text(0.01, 0.02, "Recorded single runs; preprocessing leakage, padding and training budgets limit comparisons.",
             color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    save(fig, "model_comparison.png")


def sensitivity(metrics):
    panels = [
        ("Sequence length", [("sequence_100", "100"), ("sequence_200", "200"), ("sequence_300", "300")]),
        ("Embedding dimension", [("embedding_100", "100"), ("embedding_200", "200"), ("embedding_300", "300")]),
        ("Hidden dimension", [("hidden_64", "64"), ("hidden_128", "128"), ("hidden_256", "256")]),
        ("Dropout", [("dropout_0", "0.0"), ("dropout_0p1", "0.1"), ("dropout_0p3", "0.3"), ("dropout_0p5", "0.5")])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    for ax, (title, items) in zip(axes.flat, panels):
        vals = [float(metrics[run]["accuracy"]) for run, _ in items]
        bars = ax.bar([label for _, label in items], vals, color=COLORS[0], width=0.62)
        ax.set(title=title, ylim=(0, 1.12))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{100 * val:.1f}%",
                    ha="center", fontsize=9)
    fig.suptitle("LSTM hyperparameter sensitivity — reported test accuracy", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.02, "Each panel preserves its own original runs. Repeated settings had different random states.",
             color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    save(fig, "hyperparameter_comparison.png")


def loss_comparison(history, items, title, filename, note):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for i, (run, label) in enumerate(items):
        data = [r for r in history if r["run_id"] == run]
        epochs = [int(r["epoch"]) for r in data]
        for ax, metric in zip(axes, ("train_loss", "val_loss")):
            ax.plot(epochs, [float(r[metric]) for r in data], lw=1.5, color=COLORS[i], label=label)
    for ax, title_ax in zip(axes, ("Training loss", "Validation loss")):
        ax.set(title=title_ax, xlabel="Epoch", ylabel="Weighted BCE loss")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=len(items), frameon=False)
    fig.text(0.01, 0.02, note, color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.82))
    save(fig, filename)


def error_chart():
    examples = rows("error_analysis.csv")
    lengths = [int(row["nonpadding_tokens"]) for row in examples]
    colors = [COLORS[1] if row["is_correct"] == "1" else COLORS[2] for row in examples]
    labels = [f"{row['sample_id'].replace('_', ' ').title()}\n{row['true_label']}→{row['predicted_label']}" for row in examples]
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    ax.bar(range(len(examples)), lengths, color=colors, width=0.66)
    ax.set(xticks=range(len(examples)), xticklabels=labels, ylim=(0, 330), ylabel="Non-padding tokens")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    fig.suptitle("Historical error-analysis examples", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.02, "First 5 correct and first 5 incorrect examples; 0=ham, 1=spam. Not a representative sample.",
             color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    save(fig, "error_analysis.png")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#334155", "text.color": "#1e293b"})
    metrics = {row["run_id"]: row for row in rows("metrics.csv")}
    history = rows("training_history.csv")
    accuracy_comparison(metrics)
    sensitivity(metrics)
    loss_comparison(history, [("rnn_baseline", "RNN"), ("lstm_baseline", "LSTM")],
                    "Baseline recurrent models", "baseline_loss.png",
                    "Original training budgets differ (200 vs 190 epochs).")
    loss_comparison(history, [("dropout_0", "LSTM, no dropout"), ("dropout_0p5", "LSTM, dropout 0.5"),
                              ("bilstm", "BiLSTM, dropout 0.5")],
                    "LSTM and bidirectional LSTM", "recurrent_loss.png",
                    "Single recorded runs; the 500-epoch checkpoints were not cloned.")
    loss_comparison(history, [("cnn_lstm_1", "1 conv"), ("cnn_lstm_2", "2 conv"), ("cnn_lstm_3", "3 conv")],
                    "CNN-LSTM depth comparison", "cnn_lstm_loss.png",
                    "Each historical convolutional layer was followed by max pooling.")
    error_chart()


if __name__ == "__main__":
    main()
