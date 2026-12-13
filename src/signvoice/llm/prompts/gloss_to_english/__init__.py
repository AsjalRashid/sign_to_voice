from importlib import import_module


PROMPT_VERSIONS = {
    "1.0": "v1",
    "2.0": "v2",
}


def get_prompt(version: str):
    """Load a specific gloss-to-English prompt version.

    Args:
        version: Version identifier of the prompt.

    Returns:
        Module containing the prompt definitions.

    Raises:
        ValueError: If the requested version does not exist.
    """
    module_name = PROMPT_VERSIONS.get(version)

    if module_name is None:
        raise ValueError(
            f"Unsupported prompt version: {version}"
        )

    return import_module(f".{module_name}", package=__name__)