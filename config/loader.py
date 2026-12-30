from pathlib import Path

import yaml

from config.schema import (
    AppConfig,
    CameraConfig,
    Config,
    ControlsConfig,
    InferenceConfig,
    LLMConfig,
    MediaPipeConfig,
    ModelConfig,
    SegmentationConfig,
    SmoothingConfig,
    TTSConfig,
)


def _resolve_path(value: str, root: Path) -> Path:
    """Resolve a configuration path relative to the project root."""
    path = Path(value)

    if not path.is_absolute():
        path = root / path

    return path.resolve()


def _load_smoothing(data: dict) -> SmoothingConfig:
    return SmoothingConfig(**data)


def load_config(
    config_path: Path | str | None = None,
) -> Config:
    """Load and construct the application configuration.

    Args:
        config_path (Path | str | None): Path to the YAML configuration.
            Uses the default config.yaml when None.

    Returns:
        Config: Loaded application configuration.
    """
    if config_path is None:
        config_path = Path(__file__).with_name("config.yaml")
    else:
        config_path = Path(config_path)

    config_path = config_path.resolve()
    project_root = config_path.parent.parent

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")

    app = AppConfig(**data["app"])
    camera = CameraConfig(**data["camera"])

    mediapipe_data = data["mediapipe"].copy()
    mediapipe_data["hand_model"] = _resolve_path(
        mediapipe_data["hand_model"], project_root
    )
    mediapipe_data["pose_model"] = _resolve_path(
        mediapipe_data["pose_model"], project_root
    )
    mediapipe = MediaPipeConfig(**mediapipe_data)

    static_data = data["models"]["static"].copy()
    static_data["checkpoint"] = _resolve_path(
        static_data["checkpoint"], project_root
    )
    static_data["metadata"] = _resolve_path(
        static_data["metadata"], project_root
    )
    static_model = ModelConfig(**static_data)

    dynamic_data = data["models"]["dynamic"].copy()
    dynamic_data["checkpoint"] = _resolve_path(
        dynamic_data["checkpoint"], project_root
    )
    dynamic_data["metadata"] = _resolve_path(
        dynamic_data["metadata"], project_root
    )
    dynamic_model = ModelConfig(**dynamic_data)

    inference_data = data["inference"]

    inference = InferenceConfig(
        static=_load_smoothing(inference_data["static"]),
        dynamic=_load_smoothing(inference_data["dynamic"]),
        segmentation=SegmentationConfig(
            **inference_data["segmentation"]
        ),
    )

    llm_data = data["llm"].copy()
    llm_data["model_path"] = _resolve_path(
        llm_data["model_path"], project_root
    )
    llm = LLMConfig(**llm_data)

    tts = TTSConfig(**data["tts"])
    controls = ControlsConfig(**data["controls"])

    config = Config(
        app=app,
        camera=camera,
        mediapipe=mediapipe,
        static_model=static_model,
        dynamic_model=dynamic_model,
        inference=inference,
        llm=llm,
        tts=tts,
        controls=controls,
    )

    _validate_config(config)

    return config


def _validate_config(config: Config) -> None:
    """Validate important application configuration values."""

    if config.static_model.input_dim != 63:
        raise ValueError(
            "Static MLP must use 63 input features."
        )

    if config.dynamic_model.input_dim != 147:
        raise ValueError(
            "Dynamic LSTM must use 147 input features."
        )

    if config.camera.fps <= 0:
        raise ValueError("Camera FPS must be greater than zero.")

    for name, model in (
        ("static", config.static_model),
        ("dynamic", config.dynamic_model),
    ):
        if model.enabled and not model.checkpoint.is_file():
            raise FileNotFoundError(
                f"{name.capitalize()} checkpoint not found: "
                f"{model.checkpoint}"
            )

        if model.enabled and not model.metadata.is_file():
            raise FileNotFoundError(
                f"{name.capitalize()} metadata not found: "
                f"{model.metadata}"
            )

    if config.llm.enabled and not config.llm.model_path.is_file():
        raise FileNotFoundError(
            f"LLM model not found: {config.llm.model_path}"
        )