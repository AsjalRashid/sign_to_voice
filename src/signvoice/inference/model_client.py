from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

class ModelFactory:
    
    _registry: dict[str,  Callable[..., Any]]= {}
    
    @classmethod
    def register(cls, key: str) -> Callable:
        """
        Factory method to register a new model
        
        Args:
            Key(str): A string identofying the model name
            
        Returns:
            A decorator that registers the loader class.
        """
        
        key = key.lower().strip()

        if not key:
            raise ValueError("Model registration key cannot be empty.")
        
        def decorator(subclass: type[BaseModel]) -> type[BaseModel]:
            if key in cls._registry:
                raise ValueError(f"Key {key} is already registered")
            cls._registry[key] = subclass
        
            return subclass
        
        return decorator
    
    @classmethod
    def create(cls, key: str, *args, **kwargs) -> Any:
        """Factory method to initialize a registered model"""
        
        model_loader = cls._registry.get(key)
        
        if not model_loader:
            raise ValueError(f"Unknown type '{key}'. Available: {list(cls._registry.keys())}")
        
        loader = model_loader(*args, **kwargs)

        return loader.load()
    
class BaseModel(ABC):
    """Abstract base class for model loaders"""
    def __init__(
        self,
        model_class: type[nn.Module],
        checkpoint_path: str | Path,
        model_kwargs: dict[str, Any],
        device: str | torch.device = "cpu",
    ):
        """Initialize the model loader.

        Args:
            model_class: PyTorch architecture class.
            checkpoint_path: Path to trained checkpoint.
            model_kwargs: Arguments passed to the architecture.
            device: Device used for inference.
        """
        self.model_class = model_class
        self.checkpoint_path = checkpoint_path
        self.model_kwargs = model_kwargs
        self.device = torch.device(device)
    
    def _build_model(self) -> nn.Module:
        """Instantiate the neural network architecture."""
        model = self.model_class(**self.model_kwargs)

        if not isinstance(model, nn.Module):
            raise TypeError(
                "model_class must return a torch.nn.Module."
            )

        return model

    def _load_checkpoint(self, model: nn.Module) -> nn.Module:
        """Load trained weights into the architecture."""
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]

            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]

            else:
                state_dict = checkpoint
        else:
            raise TypeError(
                "Checkpoint must contain a state dictionary."
            )

        # Remove a common prefix used when saving DataParallel models.
        cleaned_state_dict = {}

        for name, value in state_dict.items():
            if name.startswith("module."):
                name = name.removeprefix("module.")

            cleaned_state_dict[name] = value

        model.load_state_dict(
            cleaned_state_dict,
            strict=True,
        )

        return model

    @abstractmethod
    def load(self) -> nn.Module:
        """Construct, load, and return the model."""
        raise NotImplementedError
        
    
@ModelFactory.register('dynamic')
class LSTMModel(BaseModel):
    """loader for the dynamic ASL model"""
    def load(self) -> nn.Module:
        model = self._build_model()
        
        model = self._load_checkpoint(model)
        
        model.to(self.device)
        model.eval()
        
        return model
    
@ModelFactory.register('static')
class MLPModel(BaseModel):
    def load(self) -> nn.Module:
            model = self._build_model()
            
            model = self._load_checkpoint(model)
            
            model.to(self.device)
            model.eval()
            
            return model
    