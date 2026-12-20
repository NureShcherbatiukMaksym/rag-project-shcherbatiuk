"""Configuration loader for SoilScout Agronomic RAG Engine."""
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
