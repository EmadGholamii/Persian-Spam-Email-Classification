"""Binary classification training and validation-based checkpoint restoration."""
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def resolve_device(device="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)


def clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _iterate(model, loader, criterion, device, optimizer=None, collect=False):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    labels_all, predictions_all = [], []
    with torch.set_grad_enabled(training):
        for tokens, lengths, labels in loader:
            tokens, lengths, labels = tokens.to(device), lengths.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(tokens, lengths)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            predictions = (logits.detach() > 0).long()
            n = labels.numel()
            total_loss += loss.item() * n
            correct += (predictions == labels).sum().item()
            count += n
            if collect:
                labels_all.extend(labels.long().cpu().tolist())
                predictions_all.extend(predictions.cpu().tolist())
    if not count:
        raise ValueError("Empty data loader")
    result = {"loss": total_loss / count, "accuracy": correct / count}
    if collect:
        p, r, f, _ = precision_recall_fscore_support(labels_all, predictions_all, average="binary", zero_division=0)
        result.update(accuracy=float(accuracy_score(labels_all, predictions_all)),
                      precision=float(p), recall=float(r), f1=float(f),
                      confusion_matrix=confusion_matrix(labels_all, predictions_all, labels=[0, 1]).tolist())
    return result


def evaluate(model, loader, criterion, device, full_metrics=False):
    return _iterate(model, loader, criterion, device, collect=full_metrics)


def fit(model, loaders, optimizer, criterion, device, epochs, verbose=True):
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    best_loss, best_epoch, best_state = float("inf"), None, None
    history = []
    for epoch in range(1, epochs + 1):
        train = _iterate(model, loaders["train"], criterion, device, optimizer)
        val = evaluate(model, loaders["val"], criterion, device)
        row = dict(epoch=epoch, train_loss=train["loss"], val_loss=val["loss"],
                   train_accuracy=train["accuracy"], val_accuracy=val["accuracy"])
        history.append(row)
        if val["loss"] < best_loss:
            best_loss, best_epoch, best_state = val["loss"], epoch, clone_state(model)
        if verbose:
            print(f"Epoch {epoch:03d}/{epochs} | train loss={train['loss']:.4f} | "
                  f"val loss={val['loss']:.4f} | val accuracy={val['accuracy']:.2%}")
    if best_state is None:
        raise FloatingPointError("No valid checkpoint")
    model.load_state_dict(best_state)
    return history, best_epoch


def make_criterion(positive_weight, device):
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=device))


@torch.no_grad()
def error_examples(model, test_loader, device, per_group=5):
    """Keep only labels and token counts. Never export real email text or token strings."""
    model.eval()
    groups = {"correct": [], "incorrect": []}
    for tokens, lengths, labels in test_loader:
        predictions = (model(tokens.to(device), lengths.to(device)) > 0).long().cpu()
        for ids, length, true, pred in zip(tokens, lengths, labels, predictions):
            true, pred = int(true), int(pred)
            group = "correct" if true == pred else "incorrect"
            if len(groups[group]) >= per_group:
                continue
            length = int(length)
            groups[group].append({"sample_id": f"{group}_{len(groups[group]) + 1}",
                                  "true_label": true, "predicted_label": pred,
                                  "is_correct": int(true == pred), "total_tokens": ids.numel(),
                                  "padding_tokens": ids.numel() - length, "nonpadding_tokens": length,
                                  "unknown_tokens": int((ids[:length] == 1).sum())})
        if all(len(group) >= per_group for group in groups.values()):
            break
    return groups["correct"] + groups["incorrect"]
