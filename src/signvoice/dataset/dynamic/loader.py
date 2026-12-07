
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from signvoice.dataset.dynamic.dataset import (
    ASLDynamicLandmarkDataset,
)


def dynamic_collate_fn(batch):
    """Pad variable-length sequences into a batch.

    Returns:
        Without signer IDs:
            sequences: (B, T_max, 147)
            labels:    (B,)
            lengths:   (B,)

        With signer IDs:
            sequences: (B, T_max, 147)
            labels:    (B,)
            lengths:   (B,)
            person_ids:(B,)
    """
    has_person_ids = len(batch[0]) == 3

    if has_person_ids:
        sequences, labels, person_ids = zip(*batch)
    else:
        sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [sequence.shape[0] for sequence in sequences],
        dtype=torch.long,
    )

    padded_sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0.0,
    )

    labels = torch.stack(labels)

    if has_person_ids:
        person_ids = torch.stack(person_ids)

        return (
            padded_sequences,
            labels,
            lengths,
            person_ids,
        )

    return padded_sequences, labels, lengths


def create_dynamic_dataloaders(
    base_dir: str | Path = "data/processed/dynamic",
    language: str = "asl",
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    return_person: bool = False,
    persons: list[str] | None = None,
    exclude_persons: list[str] | None = None,
):
    """Create dynamic ASL train, validation, and test loaders.

    The training dataset establishes the class mapping.
    Validation and test datasets reuse the same mapping.

    Returns:
        train_loader, valid_loader, test_loader
    """
    base_dir = Path(base_dir)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    # Keep dataset tensors on CPU.
    # DataLoader transfers batches to the training device.
    train_dataset = ASLDynamicLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="train",
        allow_empty=False,
        device="cpu",
        augment=True,
        return_person=return_person,
        persons=persons,
        exclude_persons=exclude_persons,
    )

    class_names = train_dataset.classes

    valid_dataset = ASLDynamicLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="valid",
        allow_empty=True,
        device="cpu",
        augment=False,
        class_names=class_names,
        return_person=return_person,
        persons=persons,
        exclude_persons=exclude_persons,
    )

    test_dataset = ASLDynamicLandmarkDataset(
        base_dir=base_dir,
        language=language,
        split="test",
        allow_empty=True,
        device="cpu",
        augment=False,
        class_names=class_names,
        return_person=return_person,
        persons=persons,
        exclude_persons=exclude_persons,
    )

    # Verify feature dimensions.
    for dataset in (valid_dataset, test_dataset):
        for sequence in dataset.sequences:
            if sequence.shape[1] != train_dataset.FEATURE_DIM:
                raise ValueError(
                    f"Feature dimension mismatch in {dataset.split}"
                )

    common_args = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": dynamic_collate_fn,
        "drop_last": False,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **common_args,
    )

    valid_loader = (
        DataLoader(
            valid_dataset,
            shuffle=False,
            **common_args,
        )
        if len(valid_dataset) > 0
        else None
    )

    test_loader = (
        DataLoader(
            test_dataset,
            shuffle=False,
            **common_args,
        )
        if len(test_dataset) > 0
        else None
    )

    return train_loader, valid_loader, test_loader