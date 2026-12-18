"""Validate numeric input words before converting them to signed 64-bit integers."""
import numpy as np


def integer_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain integer-valued numbers.")
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)) or not np.all(array == np.trunc(array)):
            raise ValueError(f"{name} must contain finite integer values.")
    if array.size and array.dtype.kind in "uf":
        if int(array.min()) < -(1 << 63) or int(array.max()) >= 1 << 63:
            raise ValueError(f"{name} contains a value outside the int64 range.")
    return array.astype(np.int64, copy=False)
