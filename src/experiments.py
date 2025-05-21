"""Reproduce the Persian email experiments using a local CSV."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .config import EXPERIMENTS, GROUPS
from .data import load_corpus, build_loaders, positive_weight, seed_everything
from .models import SpamClassifier
from .training import fit, evaluate, resolve_device, make_criterion, error_examples
from .reporting import save_run, write_json, write_rows


def run_experiment(group, *, data_path="data/emails.csv", output_root="results/runs",
                   tokenizer="basic", seed=42, batch_size=256, workers=0, device="auto", epochs=None):
    if group not in GROUPS:
        raise ValueError(f"Unknown experiment: {group}")
    if epochs is not None and epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0 or workers < 0:
        raise ValueError("Invalid batch size or workers")
    destination = Path(output_root) / group
    archive = Path(__file__).resolve().parents[1] / "results"
    if destination.resolve().is_relative_to(archive) and not destination.resolve().is_relative_to(archive / "runs"):
        raise ValueError("Use results/runs/ to protect the archived results")
    seed_everything(seed)
    corpus = load_corpus(data_path, tokenizer, seed)
    write_json(destination / "preprocessing_summary.json", corpus.summary())
    # Vocabulary may contain terms from private emails; new runs are ignored by Git.
    write_json(destination / "vocabulary.json", corpus.vocab.to_dict())
    if group == "preprocessing":
        return corpus.summary()
    device = resolve_device(device)
    summaries = []
    for spec in EXPERIMENTS[group]:
        if epochs is not None:
            spec = replace(spec, epochs=epochs)
        seed_everything(seed)
        loaders = build_loaders(corpus, spec.max_len, batch_size, seed, workers, device.type == "cuda")
        model = SpamClassifier(len(corpus.vocab), spec).to(device)
        weight = positive_weight(corpus)
        criterion = make_criterion(weight, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate)
        history, best_epoch = fit(model, loaders, optimizer, criterion, device, spec.epochs)
        metrics = evaluate(model, loaders["test"], criterion, device, full_metrics=True)
        metadata = dict(asdict(spec), tokenizer=tokenizer, batch_size=batch_size,
                        device=str(device), positive_weight=weight,
                        total_parameters=sum(p.numel() for p in model.parameters()),
                        **corpus.summary())
        summary = save_run(destination / spec.run_id, model, history, best_epoch, metrics, metadata)
        if group == "error_analysis":
            write_rows(destination / spec.run_id / "error_analysis.csv",
                       error_examples(model, loaders["test"], device))
        summaries.append(summary)
    write_rows(destination / "summary.csv", summaries)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--data-path", default="data/emails.csv")
    parser.add_argument("--output-root", default="results/runs")
    parser.add_argument("--tokenizer", choices=("basic", "hazm"), default="basic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="Override the original epoch budget")
    args = parser.parse_args(argv)
    result = run_experiment(args.group, data_path=args.data_path, output_root=args.output_root,
                            tokenizer=args.tokenizer, seed=args.seed, batch_size=args.batch_size,
                            workers=args.workers, device=args.device, epochs=args.epochs)
    print(result)


if __name__ == "__main__":
    main()
