"""CSV ingestion, stratified 70/10/20 split and safe tensor preparation."""
from dataclasses import dataclass
from pathlib import Path
import csv
import random

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .preprocessing import PersianTokenizer, Vocabulary

LABEL_MAP = {"ham": 0, "spam": 1}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. See data/README.md.")
    texts, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain text and label columns")
        for line, row in enumerate(reader, start=2):
            label = (row["label"] or "").strip().lower()
            if label not in LABEL_MAP or row["text"] is None:
                raise ValueError(f"Invalid text or label at row {line}; expected ham/spam")
            texts.append(row["text"])
            labels.append(LABEL_MAP[label])
    if len(set(labels)) != 2:
        raise ValueError("Dataset must contain both ham and spam")
    return texts, labels


def deduplicate(texts, labels):
    """Remove exact duplicate raw texts with the same label before splitting.

    Conflicting labels are rejected rather than silently assigned.
    """
    seen = {}
    unique_texts, unique_labels = [], []
    for text, label in zip(texts, labels):
        key = text.strip()
        if key in seen:
            if seen[key] != label:
                raise ValueError("Conflicting labels for an identical email; review the local CSV.")
            continue
        seen[key] = label
        unique_texts.append(text)
        unique_labels.append(label)
    return unique_texts, unique_labels, len(texts) - len(unique_texts)


@dataclass
class PreparedCorpus:
    token_documents: dict
    labels: dict
    vocab: Vocabulary
    duplicate_count: int
    backend: str
    seed: int

    def summary(self):
        return {"split_sizes": {key: len(vals) for key, vals in self.labels.items()},
                "class_counts": {key: {"ham": vals.count(0), "spam": vals.count(1)}
                                 for key, vals in self.labels.items()},
                "vocabulary_size": len(self.vocab), "removed_exact_duplicates": self.duplicate_count,
                "tokenizer_backend": self.backend, "seed": self.seed}


def prepare_corpus(texts, labels, tokenizer_backend="basic", seed=42, tokenizer=None):
    if len(texts) != len(labels):
        raise ValueError("Texts and labels must align")
    texts, labels, removed = deduplicate(texts, labels)
    train_idx, temp_idx = train_test_split(list(range(len(texts))), test_size=0.3,
                                           stratify=labels, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=2 / 3,
                                        stratify=[labels[i] for i in temp_idx], random_state=seed)
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    tokenize = tokenizer if tokenizer is not None else PersianTokenizer(tokenizer_backend)
    documents = {split: [tokenize(texts[i]) for i in indices] for split, indices in splits.items()}
    split_labels = {split: [labels[i] for i in indices] for split, indices in splits.items()}
    vocab = Vocabulary.fit(documents["train"])
    return PreparedCorpus(documents, split_labels, vocab, removed, tokenizer_backend, seed)


def load_corpus(path, tokenizer_backend="basic", seed=42):
    texts, labels = load_csv(path)
    return prepare_corpus(texts, labels, tokenizer_backend, seed)


def build_loaders(corpus, max_len, batch_size=256, seed=42, workers=0, pin_memory=False):
    loaders = {}
    for split in ("train", "val", "test"):
        pairs = [corpus.vocab.encode(doc, max_len) for doc in corpus.token_documents[split]]
        ids = torch.tensor([pair[0] for pair in pairs], dtype=torch.long)
        lengths = torch.tensor([pair[1] for pair in pairs], dtype=torch.long)
        labels = torch.tensor(corpus.labels[split], dtype=torch.float32)
        loaders[split] = DataLoader(TensorDataset(ids, lengths, labels),
                                    batch_size=batch_size, shuffle=split == "train",
                                    generator=torch.Generator().manual_seed(seed) if split == "train" else None,
                                    num_workers=workers, pin_memory=pin_memory)
    return loaders


def positive_weight(corpus):
    labels = corpus.labels["train"]
    return labels.count(0) / labels.count(1)
