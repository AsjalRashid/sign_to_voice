"""Train an MLP classifier on processed static ASL hand landmarks.

The script creates the static ASL dataloaders, initializes an ``ASLClassifier``,
and trains it using cross-entropy loss with the Adam optimizer. Validation
accuracy is used to select and save the best checkpoint. Training metrics,
class metadata, and configuration are written to a JSON file.

The input dimension and number of classes are read from the training dataset.

Checkpoint output:
    models/asl/static/asl_mlp_best.pth

Configuration output:
    models/asl/static/asl_mlp_config.json
"""

from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn

from signvoice.dataset.static.loader import create_asl_dataloaders
from signvoice.models.mlp import ASLClassifier


BASE_DIR = Path("data\processed\static")
LANGUAGE = "asl"

CHECKPOINT_DIR = Path("models\asl\static")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "asl_mlp_best.pth"
CONFIG_PATH = CHECKPOINT_DIR / "asl_mlp_config.json"

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001

NUM_WORKERS = 0
SEED = 42


def set_seed(seed: int):
    """Set random number generators to a reproducible initial state.

    Args:
        seed (int): Seed value used by Python, NumPy, and PyTorch.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("ASL LANDMARK CLASSIFICATION - MLP TRAINING")
print(f"Device: {device}")


train_loader, valid_loader, test_loader = create_asl_dataloaders(
    base_dir=BASE_DIR,
    language=LANGUAGE,
    batch_size=BATCH_SIZE,
    num_workers=0,          # Must be 0 when tensors are already on CUDA
    pin_memory=False,       # Must be False when tensors are already on CUDA
    device=device,
)


train_dataset = train_loader.dataset

input_dim = train_dataset.feature_dim
num_classes = len(train_dataset.classes)

print("\nDATASET INFORMATION")

print(f"Language:          {LANGUAGE}")
print(f"Classes:           {num_classes}")
print(f"Input dimensions:  {input_dim}")

print(f"Training samples:  {len(train_loader.dataset)}")
print(f"Validation samples:{len(valid_loader.dataset)}")
print(f"Testing samples:   {len(test_loader.dataset)}")

print(f"Batch size:        {BATCH_SIZE}")


model = ASLClassifier(
    input_dim=input_dim,
    num_classes=num_classes,
).to(device)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nMODEL INFORMATION")
print(model)
print(f"\nTrainable parameters: {total_parameters:,}")

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)

print("\nTRAINING CONFIGURATION")

print(f"Epochs:         {EPOCHS}")
print(f"Learning rate:  {LEARNING_RATE}")

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model over the batches in one dataset epoch.

    The model is placed in training mode. For each batch, the function computes
    logits and cross-entropy loss, backpropagates the loss, and updates model
    parameters. Loss and accuracy are accumulated across all samples.

    Args:
        model (torch.nn.Module): Model to train.
        loader (DataLoader): Training loader yielding landmarks and labels.
        criterion (Callable): Loss function used to compare logits and labels.
        optimizer (torch.optim.Optimizer): Optimizer used to update parameters.
        device (torch.device): Device on which batches and model are evaluated.

    Returns:
        tuple[float, float]: Mean sample-weighted loss and accuracy percentage.
    """

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for landmarks, labels in loader:

        landmarks = landmarks.to(device)
        labels = labels.to(device)

        
        optimizer.zero_grad()

        
        outputs = model(landmarks)

        
        loss = criterion(outputs, labels)

        
        loss.backward()

    
        optimizer.step()

    
        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy




def validate_one_epoch(model, loader, criterion, device):
    """Evaluate the model on the validation dataset for one epoch.

    The model is placed in evaluation mode and inference is performed without
    gradient tracking. Loss and accuracy are accumulated across all samples.

    Args:
        model (torch.nn.Module): Model to evaluate.
        loader (DataLoader): Validation loader yielding landmarks and labels.
        criterion (Callable): Loss function used to compare logits and labels.
        device (torch.device): Device on which batches and model are evaluated.

    Returns:
        tuple[float, float]: Mean sample-weighted loss and accuracy percentage.
    """

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    
    with torch.inference_mode():

        for landmarks, labels in loader:

            landmarks = landmarks.to(device)
            labels = labels.to(device)

    
            outputs = model(landmarks)

    
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy



best_val_accuracy = -1.0
best_epoch = 0

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
}

print("\nSTARTING TRAINING")
print("=" * 60)

for epoch in range(EPOCHS):

    # Training phase.
    train_loss, train_accuracy = train_one_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
    )

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)

    status = ""

    # Validation phase.
    if valid_loader is not None:
        val_loss, val_accuracy = validate_one_epoch(
            model, valid_loader, criterion, device
        )

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)


        is_best = val_accuracy > best_val_accuracy

        if is_best:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            status = " * BEST"


            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "class_to_idx": train_dataset.class_to_idx,
                },
                MODEL_PATH,
            )

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:6.2f}%"
            f"{status}"
        )
    else:
        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:6.2f}%"
        )



with open(CONFIG_PATH, "w") as file:

    json.dump(
        {
            "language": LANGUAGE,
            "classes": list(train_dataset.classes),
            "class_to_idx": train_dataset.class_to_idx,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "best_epoch": best_epoch,
            "history": history,
        },
        file,
        indent=4,
    )
    
if valid_loader is not None:
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "num_classes": num_classes,
                "class_to_idx": train_dataset.class_to_idx,
                "epoch": epoch,
                "val_accuracy": val_accuracy,
            },
            MODEL_PATH,
        )
        
print("\nTRAINING COMPLETED")
print("=" * 60)
if valid_loader is not None:
    print(f"Best epoch:          {best_epoch}")
    print(f"Best validation acc: {best_val_accuracy:.2f}%")
    
print(f"Model saved to:      {MODEL_PATH}")
print(f"Config saved to:     {CONFIG_PATH}")