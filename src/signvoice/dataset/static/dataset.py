
"""Dataset loader for normalized ASL landmark vectors.

The dataset is organized by language, split, letter, and person.

Expected directory structure:

    base_dir/
        asl/
            train/
                A/
                    1/
                        sample_0.npy
                        sample_1.npy
                    2/
                        ...
                B/
                    1/
                        ...
            valid/
                A/
                    1/
                        ...
            test/
                ...
        <other_language>/
            train/
                ...

Each .npy file contains a one-dimensional landmark vector, such as
63 values representing 21 landmarks with XYZ coordinates.
"""

import math
from pathlib import Path
import string
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


class ASLLandmarkDataset(Dataset):
    """Load normalized ASL landmark vectors for static sign classification.

    Samples are read from person-specific folders within each letter class.
    The dataset validates and preloads all landmark vectors into memory.

    Optional augmentation applies random 3D rotation and Gaussian jitter
    to the 21 XYZ landmarks.

    Attributes:
        classes (tuple[str, ...]): Letter classes in alphabetical order.
        class_to_idx (dict[str, int]): Mapping from letter to class index.
        persons (tuple[str, ...]): Person IDs included in the dataset.
        person_to_idx (dict[str, int]): Mapping from person ID to index.
        samples (list[tuple[Path, int, str]]): Sample paths, labels, and
            corresponding person IDs.
        feature_dim (int | None): Number of features in each landmark vector.
        features (torch.Tensor): Preloaded landmark vectors.
        labels (torch.Tensor): Class indices for each sample.
        person_ids (torch.Tensor): Person indices for each sample.

    Args:
        base_dir (str | Path): Root directory containing the language folders.
        language (str): Language folder name, matched as lowercase.
        split (str): Dataset split. Must be "train", "valid", or "test".
        allow_empty (bool): Allow missing letter folders or an empty dataset.
        device (str | torch.device): Device used to store the dataset tensors.
        augment (bool | None): Enable 3D rotation and jitter. Defaults to
            True for the training split and False for other splits.
        persons (Iterable[str] | None): Person IDs to include. If None,
            all available persons are included.
        exclude_persons (Iterable[str] | None): Person IDs to exclude.
        return_person (bool): Return the person index alongside the sample
            and class label.
        max_xy_deg (float): Maximum rotation angle in degrees for the X
            and Y axes.
        max_z_deg (float): Maximum rotation angle in degrees for the Z axis.
        noise_std (float): Standard deviation of the Gaussian noise applied
            during augmentation.

    Raises:
        ValueError: If the split is invalid, required letter folders are
            missing, no samples are found, or feature dimensions are invalid.
        FileNotFoundError: If the requested dataset directory does not exist.
        TypeError: If a landmark vector contains non-numeric data.
    """

    VALID_SPLITS = {"train", "valid", "test"}

    def __init__(
        self,
        base_dir: str | Path,
        language: str,
        split: str,
        allow_empty: bool = False,
        device: str | torch.device = "cpu",
        augment: bool | None = None,
        persons: Iterable[str] | None = None,
        exclude_persons: Iterable[str] | None = None,
        return_person: bool = False,
        max_xy_deg: float = 18.0,
        max_z_deg: float = 15.0,
        noise_std: float = 0.01,
    ):
        """Initialize the dataset and load its landmark vectors.

        Args:
            base_dir (str | Path): Root directory containing the language folders.
            language (str): Language folder name, matched as lowercase.
            split (str): Dataset split. Must be "train", "valid", or "test".
            allow_empty (bool): Allow missing letter folders or an empty dataset.
            device (str | torch.device): Device used to store the dataset tensors.
            augment (bool | None): Enable 3D rotation and jitter. Defaults to
                True only for the training split.
            persons (Iterable[str] | None): Person IDs to include.
            exclude_persons (Iterable[str] | None): Person IDs to exclude.
            return_person (bool): Include the person index in each returned sample.
            max_xy_deg (float): Maximum rotation angle for the X and Y axes.
            max_z_deg (float): Maximum rotation angle for the Z axis.
            noise_std (float): Standard deviation of Gaussian landmark noise.

        Raises:
            ValueError: If the split is invalid, required letter folders are
                missing, no samples are found, or feature dimensions are invalid.
            FileNotFoundError: If the dataset directory does not exist.
            TypeError: If a landmark vector contains non-numeric data.
        """
        self.language = language.lower()
        self.split = split.lower()
        self.allow_empty = allow_empty
        self.device = torch.device(device)
        self.return_person = return_person

        self.augment = (self.split == "train") if augment is None else augment
        self.max_xy_rad = math.radians(max_xy_deg)
        self.max_z_rad = math.radians(max_z_deg)
        self.noise_std = noise_std

        if self.split not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. Expected one of {self.VALID_SPLITS}."
            )

        include = {str(p) for p in persons} if persons is not None else None
        exclude = {str(p) for p in exclude_persons} if exclude_persons else set()

        self.root = Path(base_dir) / self.language / self.split
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

        self.classes = tuple(string.ascii_uppercase)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        letter_dirs = {
            d.name.upper(): d
            for d in self.root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        }

        missing_classes = set(self.classes) - set(letter_dirs)
        if missing_classes and not self.allow_empty:
            raise FileNotFoundError(
                f"Missing letter directories in {self.root}: {sorted(missing_classes)}"
            )

        entries: list[tuple[Path, int, str]] = []
        for class_name in self.classes:
            if class_name not in letter_dirs:
                continue
            letter_dir = letter_dirs[class_name]
            label = self.class_to_idx[class_name]

            for person_dir in sorted(letter_dir.iterdir()):
                if not person_dir.is_dir() or person_dir.name.startswith("."):
                    continue
                person = person_dir.name
                if include is not None and person not in include:
                    continue
                if person in exclude:
                    continue
                for file_path in sorted(person_dir.rglob("*.npy")):
                    entries.append((file_path, label, person))

        if not entries and not self.allow_empty:
            raise ValueError(f"No samples found in {self.root}")

        self.persons = tuple(sorted({p for _, _, p in entries}))
        self.person_to_idx = {p: i for i, p in enumerate(self.persons)}
        self.samples: list[tuple[Path, int, str]] = entries

        if entries:
            vectors, labels, person_ids = [], [], []
            self.feature_dim = None

            for file_path, label, person in entries:
                vector = np.load(file_path, allow_pickle=False)

                if vector.ndim != 1:
                    raise ValueError(
                        f"Expected a 1D landmark vector, got {vector.shape} in {file_path}"
                    )

                if self.feature_dim is None:
                    self.feature_dim = vector.shape[0]
                elif vector.shape[0] != self.feature_dim:
                    raise ValueError(
                        f"Invalid feature shape {vector.shape} in {file_path}. "
                        f"Expected ({self.feature_dim},)."
                    )

                if not np.issubdtype(vector.dtype, np.number):
                    raise TypeError(f"Non-numeric landmark data in {file_path}")

                if not np.isfinite(vector).all():
                    raise ValueError(f"NaN or infinite values in {file_path}")

                vectors.append(vector.astype(np.float32, copy=False))
                labels.append(label)
                person_ids.append(self.person_to_idx[person])

            if self.augment and self.feature_dim != 63:
                raise ValueError(
                    f"3D landmark augmentation requires 63 features (21x3), got"
                    f" {self.feature_dim}."
                )

            self.features = torch.from_numpy(np.stack(vectors)).to(self.device)
            self.labels = torch.tensor(labels, dtype=torch.long, device=self.device)
            self.person_ids = torch.tensor(
                person_ids, dtype=torch.long, device=self.device
            )
        else:
            self.feature_dim = None
            self.features = torch.empty((0, 0), dtype=torch.float32, device=self.device)
            self.labels = torch.empty((0,), dtype=torch.long, device=self.device)
            self.person_ids = torch.empty((0,), dtype=torch.long, device=self.device)

    def _augment_landmarks(self, vector: torch.Tensor) -> torch.Tensor:
        """Apply random 3D rotation and Gaussian jitter to hand landmarks.

        The input vector is reshaped into 21 XYZ points. Independent random
        rotations are generated for each axis and combined before being
        applied to the landmarks. Gaussian noise is then added when enabled.

        Args:
            vector (torch.Tensor): Flattened landmark vector with 63 features.

        Returns:
            torch.Tensor: Augmented landmark vector with the original shape.
        """
        pts = vector.view(21, 3)

        rx = torch.empty((), device=self.device).uniform_(
            -self.max_xy_rad, self.max_xy_rad
        )
        ry = torch.empty((), device=self.device).uniform_(
            -self.max_xy_rad, self.max_xy_rad
        )
        rz = torch.empty((), device=self.device).uniform_(
            -self.max_z_rad, self.max_z_rad
        )

        cx, sx = torch.cos(rx), torch.sin(rx)
        cy, sy = torch.cos(ry), torch.sin(ry)
        cz, sz = torch.cos(rz), torch.sin(rz)

        zero = torch.zeros((), device=self.device)
        one = torch.ones((), device=self.device)

        Rx = torch.stack([
            torch.stack([one, zero, zero]),
            torch.stack([zero, cx, -sx]),
            torch.stack([zero, sx, cx]),
        ])
        Ry = torch.stack([
            torch.stack([cy, zero, sy]),
            torch.stack([zero, one, zero]),
            torch.stack([-sy, zero, cy]),
        ])
        Rz = torch.stack([
            torch.stack([cz, -sz, zero]),
            torch.stack([sz, cz, zero]),
            torch.stack([zero, zero, one]),
        ])

        R = Rz @ Ry @ Rx
        pts = pts @ R.T

        if self.noise_std > 0:
            pts = pts + torch.randn_like(pts) * self.noise_std

        return pts.reshape(63)

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.samples)

    def __getitem__(self, index: int):
        """Retrieve a landmark vector and its class label.

        Args:
            index (int): Index of the sample to retrieve.

        Returns:
            tuple: A tuple containing the landmark tensor and class label.
                If return_person is True, the person index is included as
                a third element.
        """
        x = self.features[index]
        if self.augment:
            x = self._augment_landmarks(x)
        if self.return_person:
            return x, self.labels[index], self.person_ids[index]
        return x, self.labels[index]
