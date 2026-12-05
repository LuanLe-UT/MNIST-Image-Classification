"""Train and evaluate ResNet18 on MNIST.
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import evaluate_and_export

if __package__:
    from .dataset import load_mnist
    from .model import create_model
else:
    from dataset import load_mnist
    from model import create_model


def main():
    parser = argparse.ArgumentParser(description="Train ResNet18 on MNIST")
    parser.add_argument("--pretrained", action="store_true", help="Download and use ImageNet weights")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_loader, validation_loader, test_loader = load_mnist(batch_size=args.batch_size)
    model = create_model(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001 if args.pretrained else 0.001)
    loss_function = nn.CrossEntropyLoss()
    best_loss, best_state, stale_epochs = float("inf"), None, 0
    history = []

    for epoch in range(args.epochs):
        model.train()
        train_loss = correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()

        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)
                validation_loss += loss_function(model(images), labels).item() * len(labels)
        validation_loss /= len(validation_loader.dataset)
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train loss {train_loss / len(train_loader.dataset):.4f}, "
            f"train accuracy {correct / len(train_loader.dataset):.4f}, "
            f"validation loss {validation_loss:.4f}"
        )
        history.append({"epoch": epoch + 1, "train_loss": train_loss / len(train_loader.dataset), "validation_loss": validation_loss})
        if validation_loss < best_loss - 0.001:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 3:
                print("Early stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    evaluate_and_export(model, test_loader, device, loss_function, "resnet18", {
        "preprocessing": {"input_size": "3 × 224 × 224", "normalization": "RGB; ToTensor [0, 1]; ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)"},
        "data": {"training": len(train_loader.dataset), "validation": len(validation_loader.dataset), "test": len(test_loader.dataset), "classes": 10},
        "hyperparameters": {"optimizer": "AdamW", "learning_rate": 0.0001 if args.pretrained else 0.001, "batch_size": args.batch_size, "max_epochs": args.epochs, "early_stopping": "patience 3, min_delta 0.001", "loss_function": "CrossEntropyLoss", "pretrained": args.pretrained},
    }, history)


if __name__ == "__main__":
    main()
