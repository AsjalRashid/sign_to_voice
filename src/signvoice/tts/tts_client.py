from __future__ import annotations 
from typing import Callable, Type
import io
import wave
from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
import sounddevice as sd
import io
import wave
from pathlib import Path
from piper_tts import PiperVoice


class TTSFactory:
    """Registry factory for instantiating TTS engines dynamically."""

    _registry: dict[str, Type[BaseTTS]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseTTS]], Type[BaseTTS]]:
        """Decorator to register a new TTS class under a string key."""
        def decorator(tts_cls: Type[BaseTTS]) -> Type[BaseTTS]:
            key = name.lower().strip()
            if key in cls._registry:
                raise ValueError(f"TTS engine '{key}' is already registered.")
            cls._registry[key] = tts_cls
            return tts_cls

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseTTS:
        """Instantiate a registered TTS engine with engine-specific kwargs."""
        key = name.lower().strip()
        if key not in cls._registry:
            available = ", ".join(cls._registry.keys()) or "none"
            raise ValueError(f"Unknown TTS engine '{name}'. Registered engines: [{available}]")

        tts_cls = cls._registry[key]
        return tts_cls(**kwargs)

    @classmethod
    def list_engines(cls) -> list[str]:
        return list(cls._registry.keys())

class BaseTTS(ABC):
    """Abstract base class for all Text-to-Speech engines."""

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        """Convert text into WAV-formatted audio bytes in memory."""
        pass

    def speak(self, text: str) -> None:
        """Synthesize text and play it immediately through the default speaker."""
        wav_bytes = self.synthesize(text)
        if not wav_bytes:
            return

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            raw_pcm = wf.readframes(wf.getnframes())

        # Piper outputs 16-bit signed integer PCM
        audio_array = np.frombuffer(raw_pcm, dtype=np.int16)
        if channels > 1:
            audio_array = audio_array.reshape(-1, channels)

        sd.play(audio_array, samplerate=sample_rate)
        sd.wait()  # Block until this sentence finishes playing

    def save_to_file(self, text: str, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.synthesize(text))
        return path

class PiperTTS(BaseTTS):
    """Local Piper TTS implementation using ONNX runtime."""

    def __init__(self, model_path: str | Path, use_cuda: bool = False):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Piper model not found at: {self.model_path}")

        self.voice = PiperVoice.load(str(self.model_path), use_cuda=use_cuda)

    def synthesize(self, text: str) -> bytes:
        if not text.strip():
            return b""

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file)

        return buffer.getvalue()
