"""Train the dynamic ASL LSTM classifier on landmark sequences.

Data:   data/processed/dynamic/asl/<split>/<sign>/<person>/*.npy  (T, 147)
Model:  an LSTM that takes (padded_sequences, lengths) and returns logits.

Each batch from the dynamic loader is (sequences, labels, lengths), where
sequences are zero-padded to the longest clip in the batch. The model must use
`lengths` (e.g. pack_padded_sequence) so padding never influences the result.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from signvoice.dataset.dynamic.loader import create_dynamic_dataloaders
from signvoice.models.lstm import LSTMClassifier



BASE_DIR = Path("data/processed/dynamic")
LANGUAGE = "asl"

CHECKPOINT_DIR = Path("weights\asl\dynamic")
MODEL_PATH = CHECKPOINT_DIR / "asl_lstm_best.pth"
CONFIG_PATH = CHECKPOINT_DIR / "asl_lstm_config.json"

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0                 


SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 5
EARLY_STOP_PATIENCE = 25       

# LSTM hyperparameters (passed to the model constructor).
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.5
BIDIRECTIONAL = True
HAND_FEATURES = True            # add wrist/palm-normalised handshape features
POOLING = "meanmax"            # masked mean+max over time ('last' = old behaviour)
LABEL_SMOOTHING = 0.1           # applied to the training loss only

NUM_WORKERS = 0
SEED = 42


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility (including dataset augmentation)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. TRAIN / EVALUATE
# ============================================================

def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over a loader; trains if an optimizer is given.

    Returns:
        (mean_loss, accuracy_percent)
    """

    training = optimizer is not None
    model.train(training)

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.inference_mode()

    with context:
        for sequences, labels, lengths in loader:
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # `lengths` stays on CPU: pack_padded_sequence requires CPU lengths.

            outputs = model(sequences, lengths)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


def save_checkpoint(path, model, epoch, val_accuracy, val_loss,
                    input_dim, num_classes, class_to_idx) -> None:
    """Save weights plus everything needed to rebuild the model for inference."""

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_accuracy": val_accuracy,
            "val_loss": val_loss,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "class_to_idx": class_to_idx,
            "model_kwargs": {
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "bidirectional": BIDIRECTIONAL,
                "pooling": POOLING,
                "hand_features": HAND_FEATURES,
            },
        },
        path,
    )


def report_weak_classes(model, loader, class_names, device, worst=8):
    """Print the lowest-accuracy classes and most common confusions."""

    model.eval()
    n = len(class_names)
    correct = [0] * n
    total = [0] * n
    confusions = Counter()

    with torch.inference_mode():
        for sequences, labels, lengths in loader:
            preds = model(sequences.to(device), lengths).argmax(dim=1).cpu()
            for true, pred in zip(labels.tolist(), preds.tolist()):
                total[true] += 1
                if true == pred:
                    correct[true] += 1
                else:
                    confusions[(true, pred)] += 1

    ranked = sorted(
        (correct[i] / total[i], i, total[i]) for i in range(n) if total[i]
    )

    print("\nWEAKEST VALIDATION CLASSES")
    for acc, i, count in ranked[:worst]:
        print(f"  {class_names[i]:<20} {100 * acc:5.1f}%  ({count} clips)")

    print("\nMOST COMMON CONFUSIONS (true -> predicted)")
    for (true, pred), count in confusions.most_common(worst):
        print(f"  {class_names[true]} -> {class_names[pred]}: {count}")


# ============================================================
# 4. MAIN
# ============================================================

def main() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("ASL DYNAMIC SIGN CLASSIFICATION - LSTM TRAINING")
    print("=" * 60)
    print(f"Device: {device}")

    # --------------------------------------------------------
    # Data (dataset tensors stay on CPU; batches are moved per step)
    # --------------------------------------------------------
    train_loader, valid_loader, test_loader = create_dynamic_dataloaders(
        base_dir=BASE_DIR,
        language=LANGUAGE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    train_dataset = train_loader.dataset
    input_dim = train_dataset.FEATURE_DIM
    num_classes = len(train_dataset.classes)

    print("\nDATASET INFORMATION")
    print("-" * 60)
    print(f"Language:           {LANGUAGE}")
    print(f"Classes:            {num_classes}")
    print(f"Input dimensions:   {input_dim}")
    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(valid_loader.dataset) if valid_loader else 0}")
    print(f"Test samples:       {len(test_loader.dataset) if test_loader else 0}")
    print(f"Batch size:         {BATCH_SIZE}")

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = LSTMClassifier(
        input_size=input_dim,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=num_classes,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL,
        pooling=POOLING,
        hand_features=HAND_FEATURES,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nMODEL INFORMATION")
    print("-" * 60)
    print(model)
    print(f"\nTrainable parameters: {trainable:,}")

    # --------------------------------------------------------
    # Loss, optimizer, scheduler
    # --------------------------------------------------------
    # Smoothing only on the training loss; validation/test use plain CE.
    train_criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE
    )

    print("\nTRAINING CONFIGURATION")
    print("-" * 60)
    print(f"Epochs:         {EPOCHS}")
    print(f"Learning rate:  {LEARNING_RATE}")
    print(f"Optimizer:      AdamW (weight decay {WEIGHT_DECAY})")
    print(f"Label smoothing: {LABEL_SMOOTHING}")
    print(f"Grad clip:      {GRAD_CLIP}")
    print(f"Early stopping: {EARLY_STOP_PATIENCE} epochs")
    print("Loss function:  CrossEntropyLoss")

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    history = {
        "train_loss": [], "train_accuracy": [],
        "val_loss": [], "val_accuracy": [], "lr": [],
    }

    print("\nSTARTING TRAINING")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, train_criterion, device, optimizer
        )
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        message = (
            f"Epoch [{epoch:03d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}%"
        )

        if valid_loader is None:
            # No validation data: step on train loss and keep the latest weights.
            scheduler.step(train_loss)
            save_checkpoint(MODEL_PATH, model, epoch, None, None,
                            input_dim, num_classes, train_dataset.class_to_idx)
            best_epoch = epoch
            print(message)
            continue

        val_loss, val_acc = run_epoch(model, valid_loader, criterion, device)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        scheduler.step(val_loss)

        # Best = higher val accuracy; ties are broken by lower val loss.
        is_best = (
            val_acc > best_val_accuracy
            or (val_acc == best_val_accuracy and val_loss < best_val_loss)
        )

        if is_best:
            best_val_accuracy = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(MODEL_PATH, model, epoch, val_acc, val_loss,
                            input_dim, num_classes, train_dataset.class_to_idx)
        else:
            stale_epochs += 1

        print(
            f"{message} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}%"
            f"{' * BEST' if is_best else ''}"
        )

        if stale_epochs >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

    # --------------------------------------------------------
    # Test the best checkpoint
    # --------------------------------------------------------
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss = test_acc = None

    if test_loader is not None:
        test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

    if valid_loader is not None:
        report_weak_classes(
            model, valid_loader, train_dataset.classes, device
        )

    # --------------------------------------------------------
    # Save configuration and history
    # --------------------------------------------------------
    with open(CONFIG_PATH, "w") as file:
        json.dump(
            {
                "language": LANGUAGE,
                "classes": list(train_dataset.classes),
                "class_to_idx": train_dataset.class_to_idx,
                "input_dim": input_dim,
                "num_classes": num_classes,
                "batch_size": BATCH_SIZE,
                "epochs_run": len(history["train_loss"]),
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "bidirectional": BIDIRECTIONAL,
                "pooling": POOLING,
                "hand_features": HAND_FEATURES,
                "label_smoothing": LABEL_SMOOTHING,
                "best_epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy if valid_loader else None,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "history": history,
            },
            file,
            indent=4,
        )

    print("\nTRAINING COMPLETED")
    print("=" * 60)
    print(f"Best epoch:          {best_epoch}")
    if valid_loader is not None:
        print(f"Best validation acc: {best_val_accuracy:.2f}%")
    if test_acc is not None:
        print(f"Test accuracy:       {test_acc:.2f}% (loss {test_loss:.4f})")
    print(f"Model saved to:      {MODEL_PATH}")
    print(f"Config saved to:     {CONFIG_PATH}")


if __name__ == "__main__":
    main()