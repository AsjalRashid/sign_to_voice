import torch
from torch.utils.data import DataLoader

from signvoice.dataset.static.dataset import ASLLandmarkDataset


def create_asl_dataloaders(
    base_dir="data/processed/static",
    language="asl",
    batch_size=32,
    num_workers=0,
    pin_memory=False,
    device: str | torch.device = "cpu",
):
    target_device = torch.device(device)

    if target_device.type == "cuda":
        num_workers = 0
        pin_memory = False

    train_dataset = ASLLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="train",
        device=target_device,
    )

    valid_dataset = ASLLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="valid",
        allow_empty=True,
        device=target_device,
    )

    test_dataset = ASLLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="test",
        allow_empty=True,
        device=target_device,
    )


    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")

    if valid_dataset.feature_dim is not None:
        if valid_dataset.feature_dim != train_dataset.feature_dim:
            raise ValueError(
                "Feature dimension mismatch between "
                "training and validation datasets."
            )

    if test_dataset.feature_dim is not None:
        if test_dataset.feature_dim != train_dataset.feature_dim:
            raise ValueError(
                "Feature dimension mismatch between "
                "training and test datasets."
            )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    valid_loader = None
    if len(valid_dataset) > 0:
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    test_loader = None
    if len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return train_loader, valid_loader, test_loader