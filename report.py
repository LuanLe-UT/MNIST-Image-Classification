"""Export model results for the static GitHub Pages dashboard."""

import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_and_export(model, loader, device, loss_function, model_id, configuration, history):
    model.eval()
    predictions, targets = [], []
    total_loss = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_function(logits, labels).item() * len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    labels = list(range(10))
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result = {
        "model": model_id,
        "performance": {
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "test_loss": total_loss / len(targets),
            "accuracy": accuracy_score(targets, predictions),
            "precision": precision_score(targets, predictions, labels=labels, average="macro", zero_division=0),
            "recall": recall_score(targets, predictions, labels=labels, average="macro", zero_division=0),
            "f1_score": f1_score(targets, predictions, labels=labels, average="macro", zero_division=0),
        },
        "configuration": configuration,
        "history": history,
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
        "f1_by_class": f1_score(targets, predictions, labels=labels, average=None, zero_division=0).tolist(),
    }
    destination = Path(__file__).resolve().parent / "docs" / "data" / f"{model_id.lower()}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Test accuracy: {result['performance']['accuracy']:.4f}")
    print(f"Saved dashboard data: {destination}")
    return result
