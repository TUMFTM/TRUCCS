import ast
import ctypes
import json
from pathlib import Path
from enum import Enum as PyEnum
from collections import deque
import numpy as np
import pandas as pd

try:
    _libc = ctypes.CDLL("libc.so.6")
except OSError:
    _libc = None

def malloc_trim(pad=0):
    """Ask glibc to release free arena memory back to the OS (no-op off Linux/glibc)."""
    if _libc is not None:
        _libc.malloc_trim(pad)

def find_free_filename(file_path: str) -> Path:
    """
    Returns a free file path as a Path object.
    If 'file_path.ext' exists, returns 'file_path_1.ext', 'file_path_2.ext', etc.
    Creates parent directories if they don't exist.
    """
    file_path = Path(file_path)  # convert to Path
    base = file_path.stem
    ext = file_path.suffix
    parent = file_path.parent

    counter = 0
    new_path = file_path

    while new_path.exists():
        counter += 1
        new_path = parent / f"{base}_{counter}{ext}"

    # Ensure parent directory exists
    new_path.parent.mkdir(parents=True, exist_ok=True)

    return new_path

# Helper to parse values that may be stored as native lists/arrays in parquet
def _parse_value(v):
    """Parse a value that may be a JSON string, Python literal, or native list/array."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            try:
                return ast.literal_eval(v)
            except Exception:
                return v
    return v

def _registered(registry, key, config_key):
    """registry[key], or an error naming the config key and the registered values."""
    if key not in registry:
        names = [getattr(k, 'name', k) for k in registry]
        raise NotImplementedError(f"No {config_key} registered for {getattr(key, 'name', key)!r}. Registered: {names}")
    return registry[key]


def _sample_range_or_fixed(v, rng):
    """Return v unchanged if it's a scalar, or a uniform random sample if it's a [min, max] range."""
    v = _parse_value(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        low, high = v
        return rng.uniform(low, high)
    return v

# Convert non-parquet-serializable objects (Enums, numpy arrays, deque, timestamps) to primitives
def serialize_cell(v):
    """Convert Enums, numpy arrays, deques, and timestamps to parquet-serializable primitives."""
    if isinstance(v, PyEnum):
        return v.value
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, deque):
        return list(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v