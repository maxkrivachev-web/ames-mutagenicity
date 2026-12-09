"""Single source of truth for every parameter of the study."""

from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Read the YAML configuration into a plain dict."""
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
