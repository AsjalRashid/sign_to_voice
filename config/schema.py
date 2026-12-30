from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class AppConfig:
    name: str
    language: str
    device: str
    mode: str


@dataclass
class CameraConfig:
    source: int
    width: int
    height: int
    fps: int
    mirror: bool
    max_read_failures: int
    start_timeout: float


@dataclass
class MediaPipeConfig:
    hand_model: Path
    pose_model: Path
    num_hands: int
    min_hand_detection_confidence: float
    min_hand_presence_confidence: float
    min_tracking_confidence: float


@dataclass
class ModelConfig:
    enabled: bool
    checkpoint: Path
    metadata: Path
    input_dim: int
    num_classes: int
    hand_selection: Optional[str] = None


@dataclass
class SmoothingConfig:
    confidence_threshold: float
    window_size: int
    vote_ratio: float
    min_margin: float
    cooldown_s: float


@dataclass
class SegmentationConfig:
    min_frames: int
    max_frames: int
    movement_threshold: float
    idle_frames: int


@dataclass
class InferenceConfig:
    static: SmoothingConfig
    dynamic: SmoothingConfig
    segmentation: SegmentationConfig


@dataclass
class LLMConfig:
    enabled: bool
    provider: str
    model_path: Path
    n_ctx: int
    n_threads: int
    n_gpu_layers: int
    max_tokens: int
    temperature: float
    prompt_version: str


@dataclass
class TTSConfig:
    enabled: bool
    provider: str
    voice: Optional[str]
    speed: float


@dataclass
class ControlsConfig:
    edit_mode: str
    finish_editing: str
    submit: str
    backspace: str
    clear: str
    quit: str
    recover: str


@dataclass
class Config:
    app: AppConfig
    camera: CameraConfig
    mediapipe: MediaPipeConfig
    static_model: ModelConfig
    dynamic_model: ModelConfig
    inference: InferenceConfig
    llm: LLMConfig
    tts: TTSConfig
    controls: ControlsConfig
