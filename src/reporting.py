"""Save results from new experiments separately from historical evidence."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .training import clone_state


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_run(destination, model, history, best_epoch, test_metrics, metadata):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "history.csv", history)
    write_json(destination / "metrics.json", dict(metadata=metadata, best_epoch=best_epoch, test=test_metrics))
    torch.save(clone_state(model), destination / "best_model.pt")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot([row["epoch"] for row in history], [row[f"{split}_{metric}"] for row in history],
                    label=split.title())
        ax.axvline(best_epoch, color="gray", linestyle=":", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(destination / "learning_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    matrix = test_metrics["confusion_matrix"]
    im = ax.imshow(matrix, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(matrix[r][c]), ha="center", va="center",
                    color="white" if matrix[r][c] > max(map(max, matrix)) / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
           xlabel="Predicted label", ylabel="True label", title="Test confusion matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(destination / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return dict(run_id=metadata["run_id"], best_epoch=best_epoch,
                best_val_loss=history[best_epoch - 1]["val_loss"],
                test_accuracy=test_metrics["accuracy"], test_precision=test_metrics["precision"],
                test_recall=test_metrics["recall"], test_f1=test_metrics["f1"])
