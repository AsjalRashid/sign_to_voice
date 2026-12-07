
import torch
import torch.nn as nn


class ASLClassifier(nn.Module):
    """MLP classifier for ASL landmark vectors.

    Architecture:
        Input -> Linear(128) -> ReLU
              -> Linear(64)  -> ReLU
              -> Linear(num_classes)

    Attributes:
        network (nn.Sequential): Neural network layers.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
    ):
        """Initialize the classifier.

        Args:
            input_dim (int): Number of input landmark features.
            num_classes (int): Number of output classes.
        """
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 45),
            nn.ReLU(),
            nn.Dropout(p=0.3), 

            nn.Linear(45, 15),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(15, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward propagation.

        Args:
            x (torch.Tensor): Input landmark batch of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Class logits.
        """
        return self.network(x)
