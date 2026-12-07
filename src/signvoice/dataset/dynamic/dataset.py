
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class ASLDynamicLandmarkDataset(Dataset):
    """Dataset for dynamic ASL landmark sequences.

    Expected directory structure:

        base_dir/
          asl/
            train/
              hello/
                P01/
                  sequence_001.npy
                P02/
                  sequence_002.npy
              thank_you/
                P01/
                  sequence_003.npy
            valid/
              hello/
                P08/
                  sequence_004.npy
            test/
              ...

    Each .npy file contains one complete sign sequence.

    Expected sequence shape:
        (T, 147)

    Each frame contains 49 landmarks:
        - 21 left-hand landmarks
        - 21 right-hand landmarks
        - 7 selected pose landmarks

    Each landmark has XYZ coordinates (49 x 3 = 147).
    """

    VALID_SPLITS = {"train", "valid", "test"}
    FEATURE_DIM = 147
    NUM_LANDMARKS = 49

    def __init__(
        self,
        base_dir: str | Path,
        language: str,
        split: str,
        allow_empty: bool = False,
        device: str | torch.device = "cpu",
        class_names: Sequence[str] | None = None,
        persons: Iterable[str] | None = None,
        exclude_persons: Iterable[str] | None = None,
        return_person: bool = False,
        augment: bool | None = None,
        max_xy_deg: float = 10.0,
        max_z_deg: float = 10.0,
        noise_std: float = 0.005,
        time_stretch_range: tuple[float, float] = (0.8, 1.2),
        frame_drop_prob: float = 0.05,
    ):
        """
        Args:
            base_dir: Root containing language directories.
            language: Language name, e.g. "asl".
            split: One of train, valid, or test.
            allow_empty: Allow an empty split.
            device: Device used to store the dataset tensors.
            class_names: Optional shared class ordering.
            persons: Only include these signer folders.
            exclude_persons: Exclude these signer folders.
            return_person: Also return signer index.
            augment: Enable augmentation. Defaults to train only.
            max_xy_deg: Maximum rotation around X and Y axes.
            max_z_deg: Maximum rotation around Z axis.
            noise_std: Standard deviation of coordinate jitter.
            time_stretch_range: Minimum and maximum temporal scale.
            frame_drop_prob: Probability of dropping each frame.
        """
        self.language = language.lower()
        self.split = split.lower()
        self.allow_empty = allow_empty
        self.device = torch.device(device)
        self.return_person = return_person

        self.augment = (
            self.split == "train"
            if augment is None
            else augment
        )

        self.max_xy_rad = math.radians(max_xy_deg)
        self.max_z_rad = math.radians(max_z_deg)
        self.noise_std = noise_std
        self.time_stretch_range = time_stretch_range
        self.frame_drop_prob = frame_drop_prob

        if self.split not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Expected one of {self.VALID_SPLITS}."
            )

        if not 0.0 <= frame_drop_prob < 1.0:
            raise ValueError(
                "frame_drop_prob must be in [0, 1)."
            )

        low, high = time_stretch_range
        if low <= 0 or high < low:
            raise ValueError(
                "Invalid time_stretch_range."
            )

        include = (
            {str(person) for person in persons}
            if persons is not None
            else None
        )

        exclude = (
            {str(person) for person in exclude_persons}
            if exclude_persons is not None
            else set()
        )

        self.root = (
            Path(base_dir)
            / self.language
            / self.split
        )

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

        # Discover sign classes or use a shared class mapping.
        if class_names is None:
            self.classes = tuple(
                sorted(
                    directory.name
                    for directory in self.root.iterdir()
                    if directory.is_dir()
                    and not directory.name.startswith(".")
                )
            )
        else:
            self.classes = tuple(class_names)

        if not self.classes and not self.allow_empty:
            raise ValueError(
                f"No sign directories found in {self.root}"
            )

        self.class_to_idx = {
            sign: index
            for index, sign in enumerate(self.classes)
        }

        sign_dirs = {
            directory.name: directory
            for directory in self.root.iterdir()
            if directory.is_dir()
            and not directory.name.startswith(".")
        }

        # Collect sequence paths and their corresponding labels.
        entries: list[tuple[Path, int, str]] = []

        for sign in self.classes:
            sign_dir = sign_dirs.get(sign)

            if sign_dir is None:
                continue

            label = self.class_to_idx[sign]

            for signer_dir in sorted(sign_dir.iterdir()):
                if (
                    not signer_dir.is_dir()
                    or signer_dir.name.startswith(".")
                ):
                    continue

                signer = signer_dir.name

                if include is not None and signer not in include:
                    continue

                if signer in exclude:
                    continue

                for file_path in sorted(
                    signer_dir.rglob("*.npy")
                ):
                    entries.append(
                        (file_path, label, signer)
                    )

        if not entries and not self.allow_empty:
            raise ValueError(
                f"No sequences found in {self.root}"
            )

        self.samples = entries

        # Signer bookkeeping.
        self.persons = tuple(
            sorted({signer for _, _, signer in entries})
        )

        self.person_to_idx = {
            signer: index
            for index, signer in enumerate(self.persons)
        }

        # Load and validate all sequences.
        self.sequences = []
        labels = []
        person_ids = []

        for file_path, label, signer in entries:
            sequence = np.load(
                file_path,
                allow_pickle=False,
            )

            if sequence.ndim != 2:
                raise ValueError(
                    f"Expected (T, 147), got {sequence.shape} "
                    f"in {file_path}"
                )

            if sequence.shape[0] == 0:
                raise ValueError(
                    f"Empty sequence in {file_path}"
                )

            if sequence.shape[1] != self.FEATURE_DIM:
                raise ValueError(
                    f"Expected {self.FEATURE_DIM} features per frame, "
                    f"got {sequence.shape[1]} in {file_path}"
                )

            if not np.issubdtype(
                sequence.dtype,
                np.number,
            ):
                raise TypeError(
                    f"Non-numeric data in {file_path}"
                )

            if not np.isfinite(sequence).all():
                raise ValueError(
                    f"NaN or infinite values in {file_path}"
                )

            tensor = torch.from_numpy(
                sequence.astype(np.float32, copy=False)
            )

            self.sequences.append(
                tensor.to(self.device)
            )

            labels.append(label)
            person_ids.append(
                self.person_to_idx[signer]
            )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long,
            device=self.device,
        )

        self.person_ids = torch.tensor(
            person_ids,
            dtype=torch.long,
            device=self.device,
        )

        if not entries:
            self.labels = torch.empty(
                (0,),
                dtype=torch.long,
                device=self.device,
            )

            self.person_ids = torch.empty(
                (0,),
                dtype=torch.long,
                device=self.device,
            )

    def _rotate_sequence(
        self,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one small 3D rotation consistently across frames."""
        points = sequence.reshape(
            -1,
            self.NUM_LANDMARKS,
            3,
        )

        rx = torch.empty(
            (),
            device=sequence.device,
        ).uniform_(
            -self.max_xy_rad,
            self.max_xy_rad,
        )

        ry = torch.empty(
            (),
            device=sequence.device,
        ).uniform_(
            -self.max_xy_rad,
            self.max_xy_rad,
        )

        rz = torch.empty(
            (),
            device=sequence.device,
        ).uniform_(
            -self.max_z_rad,
            self.max_z_rad,
        )

        cx, sx = torch.cos(rx), torch.sin(rx)
        cy, sy = torch.cos(ry), torch.sin(ry)
        cz, sz = torch.cos(rz), torch.sin(rz)

        zero = torch.zeros((), device=sequence.device)
        one = torch.ones((), device=sequence.device)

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

        rotation = Rz @ Ry @ Rx

        points = points @ rotation.T

        return points.reshape(-1, self.FEATURE_DIM)

    def _add_jitter(
        self,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Add small random noise to landmark coordinates."""
        if self.noise_std <= 0:
            return sequence

        return (
            sequence
            + torch.randn_like(sequence) * self.noise_std
        )

    def _time_stretch(
        self,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Change sequence duration using temporal interpolation."""
        original_length = sequence.shape[0]

        if original_length < 2:
            return sequence

        low, high = self.time_stretch_range

        scale = torch.empty(
            (),
            device=sequence.device,
        ).uniform_(low, high).item()

        new_length = max(
            2,
            round(original_length * scale),
        )

        # Interpolate along the time dimension.
        # Input shape: (1, features, time)
        sequence = sequence.transpose(0, 1).unsqueeze(0)

        stretched = F.interpolate(
            sequence,
            size=new_length,
            mode="linear",
            align_corners=False,
        )

        # Return to (time, features).
        return stretched.squeeze(0).transpose(0, 1)

    def _drop_frames(
        self,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Randomly remove frames while preserving temporal order."""
        if sequence.shape[0] <= 2:
            return sequence

        keep_mask = (
            torch.rand(
                sequence.shape[0],
                device=sequence.device,
            )
            >= self.frame_drop_prob
        )

        # Always retain at least two frames.
        if keep_mask.sum() < 2:
            indices = torch.randperm(
                sequence.shape[0],
                device=sequence.device,
            )[:2]

            keep_mask[indices] = True

        return sequence[keep_mask]

    def _augment_sequence(
        self,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatial and temporal augmentation."""
        sequence = self._rotate_sequence(sequence)
        sequence = self._add_jitter(sequence)
        sequence = self._time_stretch(sequence)
        sequence = self._drop_frames(sequence)

        return sequence

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sequence = self.sequences[index]

        if self.augment:
            sequence = self._augment_sequence(sequence)

        label = self.labels[index]

        if self.return_person:
            return (
                sequence,
                label,
                self.person_ids[index],
            )

        return sequence, label
