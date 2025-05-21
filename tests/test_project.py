import csv
from pathlib import Path

import nbformat
import pytest
import torch
from PIL import Image

from src.config import Experiment, EXPERIMENTS
from src.data import prepare_corpus, deduplicate, build_loaders, positive_weight
from src.models import SpamClassifier
from src.preprocessing import PersianTokenizer, Vocabulary, PAD, UNK
from src.training import clone_state, fit, evaluate, make_criterion, error_examples


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def synthetic_rows():
    # Invented emails with no identifying information. Distinct suffixes make raw rows unique.
    alphabet = "ابتثجچحخدذرزسشصضطظعغفقکگلمنوهی"
    texts, labels = [], []
    for i in range(60):
        labels.append(i % 2)
        texts.append(("پیشنهاد خرید محصول " if i % 2 else "سلام جلسه مطالعه ") +
                     alphabet[i // len(alphabet)] + alphabet[i % len(alphabet)])
    return texts, labels


def test_persian_tokenizer_and_vocabulary():
    tokenize = PersianTokenizer("basic")
    assert tokenize("سلام، كتاب يک 123 و test") == ["سلام", "کتاب"]
    vocab = Vocabulary.fit([["shared", "train"], ["shared", "train"], ["shared", "rare"]])
    assert "shared" in vocab.high_document_frequency and "shared" not in vocab.token_to_id
    assert "rare" not in vocab.token_to_id
    ids, length = vocab.encode(["shared", "train", "unseen"], 5)
    assert length == 2 and ids == [vocab.token_to_id["train"], UNK, PAD, PAD, PAD]
    assert vocab.encode([], 3) == ([UNK, PAD, PAD], 1)
    assert Vocabulary.from_dict(vocab.to_dict()).to_dict() == vocab.to_dict()


def test_train_only_vocabulary_and_split():
    texts = [f"doc{i} shared" for i in range(60)]
    labels = [i % 2 for i in range(60)]
    # Inject a simple tokenizer to make vocabulary provenance independently inspectable.
    corpus = prepare_corpus(texts, labels, tokenizer=lambda text: text.split(), seed=42)
    assert corpus.summary()["split_sizes"] == {"train": 42, "val": 6, "test": 12}
    train_terms = {word for doc in corpus.token_documents["train"] for word in doc}
    for split in ("val", "test"):
        for doc in corpus.token_documents[split]:
            assert doc[0] not in train_terms
            assert doc[0] not in corpus.vocab.token_to_id
    assert "shared" in corpus.vocab.high_document_frequency
    assert positive_weight(corpus) == 1
    assert deduplicate(["a", "a", "b"], [0, 0, 1]) == (["a", "b"], [0, 1], 1)
    with pytest.raises(ValueError):
        deduplicate(["same", "same"], [0, 1])


def test_all_models_ignore_trailing_padding():
    for architecture, layers in (("rnn", 0), ("lstm", 0), ("bilstm", 0),
                                  ("cnn_lstm", 1), ("cnn_lstm", 2), ("cnn_lstm", 3)):
        spec = Experiment("test", architecture, embedding_dim=8, hidden_dim=6, conv_layers=layers)
        model = SpamClassifier(20, spec).eval()
        short = torch.tensor([[2, 3, 4], [5, 0, 0]])
        padded = torch.nn.functional.pad(short, (0, 9))
        lengths = torch.tensor([3, 1])
        with torch.no_grad():
            a, b = model(short, lengths), model(padded, lengths)
            assert a.shape == (2,)
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), architecture
            assert model(torch.tensor([[2]]), torch.tensor([1])).shape == (1,)


def test_checkpoint_and_batch_size_one():
    texts, labels = synthetic_rows()
    corpus = prepare_corpus(texts, labels)
    loaders = build_loaders(corpus, max_len=12, batch_size=5)
    spec = Experiment("test", embedding_dim=8, hidden_dim=8, epochs=2)
    model = SpamClassifier(len(corpus.vocab), spec)
    initial = clone_state(model)
    with torch.no_grad():
        model.fc.weight.add_(1)
    assert not torch.equal(initial["fc.weight"], model.fc.weight)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = make_criterion(positive_weight(corpus), "cpu")
    history, best = fit(model, loaders, optimizer, criterion, "cpu", 2, verbose=False)
    assert best in (1, 2)
    assert evaluate(model, loaders["val"], criterion, "cpu")["loss"] == pytest.approx(
        min(row["val_loss"] for row in history))
    metrics = evaluate(model, loaders["test"], criterion, "cpu", full_metrics=True)
    assert 0 <= metrics["f1"] <= 1
    assert sum(map(sum, metrics["confusion_matrix"])) == len(loaders["test"].dataset)
    examples = error_examples(model, loaders["test"], "cpu")
    assert examples and all(set(row) == {"sample_id", "true_label", "predicted_label", "is_correct",
                                        "total_tokens", "padding_tokens", "nonpadding_tokens", "unknown_tokens"}
                            for row in examples)


def test_end_to_end_synthetic_csv(tmp_path):
    from src.experiments import run_experiment
    texts, labels = synthetic_rows()
    file = tmp_path / "synthetic.csv"
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows((text, "spam" if label else "ham") for text, label in zip(texts, labels))
    output = tmp_path / "runs"
    summary = run_experiment("preprocessing", data_path=file, output_root=output)
    assert summary["split_sizes"] == {"train": 42, "val": 6, "test": 12}
    results = run_experiment("error_analysis", data_path=file, output_root=output, epochs=1,
                             device="cpu", batch_size=8)
    assert len(results) == 1
    folder = output / "error_analysis" / "cnn_lstm_error_analysis"
    assert all((folder / f).is_file() for f in ("history.csv", "metrics.json", "best_model.pt",
                                              "learning_curves.png", "confusion_matrix.png", "error_analysis.csv"))
    assert len(EXPERIMENTS["hyperparameters"]) == 10
    with pytest.raises(FileNotFoundError):
        run_experiment("preprocessing", data_path=tmp_path / "missing.csv", output_root=output)


def test_notebooks_and_archived_results():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 7
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
    def read_rows(name):
        with (ROOT / "results" / name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    metrics, history, images, examples = map(read_rows, ["metrics.csv", "training_history.csv",
                                                        "original_image_index.csv", "error_analysis.csv"])
    assert len(metrics) == 20 and sum(bool(row["accuracy"]) for row in metrics) == 19
    assert len(history) == 9390
    for run in metrics:
        rows = [r for r in history if r["run_id"] == run["run_id"]]
        assert len(rows) == int(run["epochs"])
        assert min(float(r["val_loss"]) for r in rows) == float(run["min_val_loss"])
    assert len(images) == 19 and len(examples) == 10
    assert sum(r["is_correct"] == "0" and r["true_label"] == "1" for r in examples) == 4
    assert all("text" not in r and int(r["total_tokens"]) == int(r["nonpadding_tokens"]) + int(r["padding_tokens"])
               for r in examples)
    for row in images:
        with Image.open(ROOT / "results" / row["path"]) as image:
            assert image.format == "PNG"
            image.verify()
