from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable
from llama_cpp import Llama

class LLMFactory:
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
        
        def decorator(subclass: type[BaseLLMClient]) -> type[BaseLLMClient]:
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

class BaseLLMClient(ABC):

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Generate a response from the language model.

        Args:
            prompt: User prompt containing the gloss sequence.
            system_prompt: Optional system-level instructions.

        Returns:
            Generated text response.
        """
    
@LLMFactory.register("llama_cpp")
class LlamaCppClient(BaseLLMClient):
    """Client for local GGUF models using llama.cpp."""

    def __init__(
        self,
        model_path: str | Path = "weights/llm/qwen2.5-3b-instruct-q5_k_m.gguf",
        n_ctx: int = 2048,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ):
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"GGUF model not found: {model_path}"
            )

        self.max_tokens = max_tokens
        self.temperature = temperature

        self.model = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        response = self.model.create_chat_completion(
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        return response["choices"][0]["message"]["content"].strip()
    