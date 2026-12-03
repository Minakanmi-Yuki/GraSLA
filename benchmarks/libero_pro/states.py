"""Load released Pro simulator states."""
import pickle
import zipfile


def load_states(path):
    import numpy as np
    import torch
    try:
        value = torch.load(path, weights_only=False, map_location="cpu")
    except (RuntimeError, ValueError, KeyError, pickle.UnpicklingError):
        # The upstream init-state generator also emits a compressed NumPy pickle.
        with zipfile.ZipFile(path) as archive:
            value = pickle.loads(archive.read("archive/data.pkl"))
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or len(value) < 50 or not np.isfinite(value).all():
        raise ValueError(f"Expected >=50 finite simulator states: {path}, shape={value.shape}")
    return value
