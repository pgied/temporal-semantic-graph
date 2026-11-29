from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Absolute path for a path from the config. Relative paths are taken from the project root,
    so the stages work from any working directory."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
