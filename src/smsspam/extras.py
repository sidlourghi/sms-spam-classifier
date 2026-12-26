"""Values stored beside the models, and ignored once their model was retrained."""

import json
from pathlib import Path

from smsspam.languages import LANGUAGES
from smsspam.load import write_json
from smsspam.model import fingerprint


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_extra(models_dir: Path, file_name: str, code: str, values: dict[str, float]) -> None:
    model_path = models_dir / LANGUAGES[code].model_path.name
    path = models_dir / file_name
    write_json({**_read(path), code: {**values, "model": fingerprint(model_path)}}, path)


def load_extras(models_dir: Path, file_name: str) -> dict[str, dict]:
    """Only the values that were chosen for the current models, by language."""
    extras = {}
    for code, values in _read(models_dir / file_name).items():
        model = values.pop("model")
        path = models_dir / LANGUAGES[code].model_path.name
        if path.exists() and fingerprint(path) == model:
            extras[code] = values
    return extras
