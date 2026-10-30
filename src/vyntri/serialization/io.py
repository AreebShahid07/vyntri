"""Model persistence.

The artifact is a **zip archive** containing ``metadata.json`` (all scalar
state) plus one ``.npy`` per numpy array. There is no pickle involved, so
loading a model file can never execute arbitrary code (unlike torch.save).

Layout::

    model.vyntri
      metadata.json   -> {"format", "vyntri_version", "schema_version", "state"}
      arrays/arr_0.npy, ...

``state`` mirrors the model state dict with numpy arrays replaced by
``{"__vyntri_array__": "<name>"}`` markers; loading restores them in place.

The schema is versioned: loading a newer/unknown schema is rejected
explicitly. Pretrained backbone weights are NOT stored -- the backbone is
reconstructed from the saved config (its pretrained weights are
deterministic given the registry identity). Fine-tuned weights, when
present, are stored as ``.npy`` arrays like any other state.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .._version import __version__
from ..config import SCHEMA_VERSION
from ..exceptions import SerializationError

FORMAT_ID = "vyntri-model"
_ARRAY_MARKER = "__vyntri_array__"


def _sanitize(value: Any) -> Any:
    """Recursively convert numpy scalars to Python scalars (JSON-safe)."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def _split_arrays(obj: Any, arrays: Dict[str, np.ndarray]) -> Any:
    """Replace numpy arrays with markers; collect arrays into ``arrays``."""
    if isinstance(obj, np.ndarray):
        name = f"arr_{len(arrays)}"
        arrays[name] = obj
        return {_ARRAY_MARKER: name}
    if isinstance(obj, dict):
        return {k: _split_arrays(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_split_arrays(v, arrays) for v in obj]
    return obj


def _restore_arrays(obj: Any, arrays: Dict[str, np.ndarray]) -> Any:
    """Restore array markers back into numpy arrays."""
    if isinstance(obj, dict):
        if _ARRAY_MARKER in obj:
            name = obj[_ARRAY_MARKER]
            if name not in arrays:
                raise SerializationError(f"Model file is missing array {name!r}.")
            return arrays[name]
        return {k: _restore_arrays(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_arrays(v, arrays) for v in obj]
    return obj


def save_model(state: Dict[str, Any], path: str) -> str:
    """Persist a model state dict to ``path`` (e.g. ``model.vyntri``)."""
    sanitized = _sanitize(state)
    arrays: Dict[str, np.ndarray] = {}
    json_state = _split_arrays(sanitized, arrays)

    metadata = {
        "format": FORMAT_ID,
        "vyntri_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "state": json_state,
    }
    try:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", json.dumps(metadata, default=str))
            for name, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, arr)
                zf.writestr(f"arrays/{name}.npy", buf.getvalue())
    except Exception as exc:
        raise SerializationError(f"Could not save model to {path}: {exc}") from exc
    return path


def load_model(path: str) -> Dict[str, Any]:
    """Load a model state dict saved with :func:`save_model`."""
    path = str(path)
    if not Path(path).is_file():
        raise SerializationError(f"Model file not found: {path}")
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            if "metadata.json" not in names:
                raise SerializationError(
                    f"{path} is not a Vyntri model file (missing metadata.json)."
                )
            metadata = json.loads(zf.read("metadata.json").decode("utf-8"))
            arrays = {
                p.split("/")[-1][: -len(".npy")]: np.load(io.BytesIO(zf.read(p)))
                for p in names
                if p.startswith("arrays/") and p.endswith(".npy")
            }
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(
            f"Could not read model from {path}: {exc}. The file may be corrupt or "
            "not a Vyntri model."
        ) from exc

    if not isinstance(metadata, dict) or metadata.get("format") != FORMAT_ID:
        raise SerializationError(f"{path} is not a Vyntri model file.")
    schema = metadata.get("schema_version")
    if schema != SCHEMA_VERSION:
        raise SerializationError(
            f"Model schema version {schema} is not supported by this Vyntri "
            f"(expected {SCHEMA_VERSION}). Re-save the model with the current version."
        )
    state = _restore_arrays(metadata.get("state", {}), arrays)
    if "classifier" not in state or "classes_" not in state:
        raise SerializationError(
            f"{path} is missing required model state (classifier/classes_)."
        )
    return state
