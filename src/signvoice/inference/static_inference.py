"""Static ASL inference using a trained MLP and its JSON configuration."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class StaticPrediction:
    """Prediction from the static sign classifier.

    Attributes:
        label: Predicted class label.
        class_id: Index of the predicted class.
        confidence: Softmax probability of the predicted class.
    """

    label: str
    class_id: int
    confidence: float


class StaticInference:
    """Run static sign classification using a loaded MLP.

    Args:
        model: Loaded static MLP.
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

        if self.feature_dim <= 0:
            raise ValueError("input_dim must be positive.")

        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive.")

    def predict(
        self,
        features: np.ndarray | Sequence[float],
    ) -> StaticPrediction:
        """Predict a class from one normalized landmark vector.

        Args:
            features: Input vector with shape (input_dim,).

        Returns:
            StaticPrediction containing the predicted class and
            confidence.

        Raises:
            ValueError: If the input shape or values are invalid.
            RuntimeError: If the model output is invalid.
        """
        features = np.asarray(features, dtype=np.float32)

        if features.shape != (self.feature_dim,):
            raise ValueError(
                f"Expected {self.feature_dim} features, "
                f"received shape {features.shape}."
            )

        if not np.isfinite(features).all():
            raise ValueError("Input contains NaN or infinity.")

        # Shape: (input_dim,) -> (1, input_dim)
        input_tensor = torch.from_numpy(features).unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        with torch.inference_mode():
            logits = self.model(input_tensor)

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

        return StaticPrediction(
            label=self.class_names[class_id],
            class_id=class_id,
            confidence=float(confidence.item()),
        )

    def predict_batch(
        self,
        features: np.ndarray,
    ) -> list[StaticPrediction]:
        """Predict classes for a batch of landmark vectors.

        Args:
            features: Array with shape (batch_size, input_dim).

        Returns:
            List of predictions.
        """
        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2:
            raise ValueError(
                "Expected input shape (batch_size, input_dim)."
            )

        if features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features per sample, "
                f"received {features.shape[1]}."
            )

        if not np.isfinite(features).all():
            raise ValueError("Input contains NaN or infinity.")

        input_tensor = torch.from_numpy(features).to(self.device)

        with torch.inference_mode():
            logits = self.model(input_tensor)

            if isinstance(logits, tuple):
                logits = logits[0]

            if logits.shape != (
                features.shape[0],
                self.num_classes,
            ):
                raise RuntimeError(
                    "Unexpected model output shape: "
                    f"{tuple(logits.shape)}."
                )

            probabilities = torch.softmax(logits, dim=1)
            confidences, class_ids = probabilities.max(dim=1)

        return [
            StaticPrediction(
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
        features: np.ndarray,
    ) -> np.ndarray:
        """Return class probabilities for one static landmark vector."""
        features = np.asarray(features, dtype=np.float32)

        if features.shape != (self.feature_dim,):
            raise ValueError(
                f"Expected {self.feature_dim} features, "
                f"received {features.shape}."
            )

        if not np.isfinite(features).all():
            raise ValueError("Input contains NaN or infinity.")

        tensor = torch.from_numpy(features).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)

            if isinstance(logits, tuple):
                logits = logits[0]

            probabilities = torch.softmax(logits, dim=1)

        return probabilities[0].cpu().numpy()