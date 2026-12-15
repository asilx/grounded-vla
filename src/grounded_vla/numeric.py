"""Validate physical values before NumPy can coerce flags or text to numbers."""

import math
from decimal import Decimal
from numbers import Real

import numpy as np


def finite_number(value, name):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (Real, Decimal))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} requires finite numeric values")
    return float(value)


def finite_float32_array(values, name):
    # Keep individual types in mixed sequences such as [False, 0.05].
    dtype = object if isinstance(values, (list, tuple)) else None
    array = np.asarray(values, dtype=dtype)
    with np.errstate(over="ignore"):
        if array.dtype.kind == "O":
            numbers = (finite_number(value, name) for value in array.flat)
            result = np.fromiter(numbers, dtype=np.float32, count=array.size).reshape(array.shape)
        elif array.dtype.kind in "iuf":
            result = array.astype(np.float32, copy=False)
        else:
            raise ValueError(f"{name} requires real numeric values")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite in float32")
    return result


def state_vector(values, dimension, name="Observed state"):
    state = finite_float32_array(values, name)
    if state.shape != (dimension,):
        raise ValueError(f"{name} must have shape ({dimension},)")
    return state
