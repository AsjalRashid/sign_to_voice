"""Dynamic sign-language inference using a trained LSTM.

This module classifies complete sign sequences from normalized
MediaPipe landmark vectors.

Expected input:
    A sequence with shape (sequence_length, input_dim).

For the current ASL dynamic model:
    input_dim = 147
    num_classes = 34

The LSTM is expected to accept:
    model(sequence_batch, lengths)

where sequence_batch has shape (batch_size, max_sequence_length,
input_dim), and lengths contains the original sequence lengths.

The model should return class logits with shape
(batch_size, num_classes).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class DynamicPrediction:
    """Prediction returned by the dynamic sign classifier.

    Attributes:
        label: Predicted sign/gloss.
        class_id: Index of the predicted class.
        confidence: Softmax probability of the predicted class.
    """

    label: str
    class_id: int
    confidence: float


class DynamicInference:
    """Run dynamic sign classification using a loaded LSTM.

    Args:
        model: Loaded dynamic LSTM model.
        config_path: Path to the model's JSON configuration.
        device: Device used for inference.
    """

    def __init__(
        self,
        model: nn.Module,
        config_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> None:
        """Initialize inference and load class information."""
        self.model = model
        self.device = torch.device(device)

        config_path = Path(config_path)

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Model configuration not found: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as file:
            self.config = json.load(file)

        self.class_names = self.config["classes"]
        self.class_to_idx = self.config["class_to_idx"]

        self.feature_dim = int(self.config["input_dim"])
        self.num_classes = int(self.config["num_classes"])

        self._validate_config()

        self.model.to(self.device)
        self.model.eval()

    def _validate_config(self) -> None:
        """Validate class mapping and model dimensions."""
        if len(self.class_names) != self.num_classes:
            raise ValueError(
                "The number of classes in the JSON config "
                "does not match num_classes."
            )

        expected_mapping = {
            name: index
            for index, name in enumerate(self.class_names)
        }

        if self.class_to_idx != expected_mapping:
            raise ValueError(
                "class_to_idx does not match the order of classes."
            )

        if self.feature_dim != 147:
            raise ValueError(
                f"Expected dynamic input_dim 147, "
                f"received {self.feature_dim}."
            )

        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive.")

    def _prepare_sequence(
        self,
        sequence: np.ndarray | Sequence[Sequence[float]],
    ) -> torch.Tensor:
        """Validate and convert one sequence to a tensor.

        Args:
            sequence: Landmark sequence with shape
                (sequence_length, input_dim).

        Returns:
            Tensor with shape (sequence_length, input_dim).

        Raises:
            ValueError: If the sequence is empty or invalid.
        """
        sequence = np.asarray(sequence, dtype=np.float32)

        if sequence.ndim != 2:
            raise ValueError(
                "Expected sequence shape "
                "(sequence_length, input_dim)."
            )

        if sequence.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features per frame, "
                f"received {sequence.shape[1]}."
            )

        if sequence.shape[0] == 0:
            raise ValueError("Sequence cannot be empty.")

        if not np.isfinite(sequence).all():
            raise ValueError(
                "Sequence contains NaN or infinity."
            )

        return torch.from_numpy(sequence)

    def predict(
        self,
        sequence: np.ndarray | Sequence[Sequence[float]],
    ) -> DynamicPrediction:
        """Predict the sign represented by one sequence.

        Args:
            sequence: Landmark sequence with shape
                (sequence_length, input_dim).

        Returns:
            DynamicPrediction containing the predicted gloss
            and confidence.
        """
        sequence_tensor = self._prepare_sequence(sequence)

        sequence_length = sequence_tensor.shape[0]

        # Add batch dimension:
        # (T, features) -> (1, T, features)
        sequence_tensor = sequence_tensor.unsqueeze(0)
        sequence_tensor = sequence_tensor.to(self.device)

        # Original sequence length, excluding padding.
        lengths = torch.tensor(
            [sequence_length],
            dtype=torch.long,
            device="cpu",
        )

        with torch.inference_mode():
            logits = self.model(sequence_tensor, lengths)

            if isinstance(logits, tuple):
                logits = logits[0]

            if not isinstance(logits, torch.Tensor):
                raise RuntimeError(
                    "The model must return a tensor of logits."
                )

            if logits.shape != (1, self.num_classes):
                raise RuntimeError(
                    f"Expected output shape (1, {self.num_classes}), "
                    f"received {tuple(logits.shape)}."
                )

            probabilities = torch.softmax(logits, dim=1)

            confidence, class_id = probabilities.max(dim=1)

        class_id = int(class_id.item())

        return DynamicPrediction(
            label=self.class_names[class_id],
            class_id=class_id,
            confidence=float(confidence.item()),
        )

    def predict_batch(
        self,
        sequences: Sequence[
            np.ndarray | Sequence[Sequence[float]]
        ],
    ) -> list[DynamicPrediction]:
        """Predict signs for a batch of variable-length sequences.

        Sequences are padded to the longest sequence in the batch.
        Original lengths are passed to the LSTM so padding can be
        excluded from its sequence processing.

        Args:
            sequences: Collection of sequences, each with shape
                (sequence_length, input_dim).

        Returns:
            List of DynamicPrediction objects.
        """
        if not sequences:
            raise ValueError("sequences cannot be empty.")

        sequence_tensors = [
            self._prepare_sequence(sequence)
            for sequence in sequences
        ]

        lengths = torch.tensor(
            [sequence.shape[0] for sequence in sequence_tensors],
            dtype=torch.long,
            device="cpu",
        )

        # Shape:
        # (batch_size, max_sequence_length, input_dim)
        padded_sequences = pad_sequence(
            sequence_tensors,
            batch_first=True,
            padding_value=0.0,
        )

        padded_sequences = padded_sequences.to(self.device)

        with torch.inference_mode():
            logits = self.model(padded_sequences, lengths)

            if isinstance(logits, tuple):
                logits = logits[0]

            if not isinstance(logits, torch.Tensor):
                raise RuntimeError(
                    "The model must return a tensor of logits."
                )

            expected_shape = (
                len(sequences),
                self.num_classes,
            )

            if logits.shape != expected_shape:
                raise RuntimeError(
                    f"Expected output shape {expected_shape}, "
                    f"received {tuple(logits.shape)}."
                )

            probabilities = torch.softmax(logits, dim=1)

            confidences, class_ids = probabilities.max(dim=1)

        return [
            DynamicPrediction(
                label=self.class_names[class_id],
                class_id=class_id,
                confidence=float(confidence),
            )
            for class_id, confidence in zip(
                class_ids.tolist(),
                confidences.tolist(),
            )
        ]
    def predict_proba(
        self,
        sequence: np.ndarray,
    ) -> np.ndarray:
        """Return class probabilities for one complete sign sequence."""
        sequence_tensor = self._prepare_sequence(sequence)

        sequence_length = sequence_tensor.shape[0]

        sequence_tensor = sequence_tensor.unsqueeze(0)
        sequence_tensor = sequence_tensor.to(self.device)

        lengths = torch.tensor(
            [sequence_length],
            dtype=torch.long,
        )

        with torch.inference_mode():
            logits = self.model(sequence_tensor, lengths)

            if isinstance(logits, tuple):
                logits = logits[0]

            probabilities = torch.softmax(logits, dim=1)

        return probabilities[0].cpu().numpy()