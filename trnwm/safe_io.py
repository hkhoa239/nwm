"""Safe loading of third-party trajectory pickles.

traj_data.pkl files come from an external release. Unpickling arbitrary data can execute code, so we
use an allow-list unpickler that only reconstructs numpy arrays and plain containers, and convert
everything once into a single .npz index (no pickles are loaded afterwards).
"""
import pickle
import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("builtins", "list"), ("builtins", "dict"), ("collections", "OrderedDict"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_pickle(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def load_traj(path):
    """Return (positions[N,2] float64 metres, yaw[N] float64 radians) or None if malformed."""
    d = load_pickle(path)
    try:
        pos = np.asarray(d["position"], dtype=np.float64).reshape(-1, 2)
        yaw = np.asarray(d["yaw"], dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if len(pos) != len(yaw) or len(pos) < 2 or not np.isfinite(pos).all() or not np.isfinite(yaw).all():
        return None
    return pos, yaw
