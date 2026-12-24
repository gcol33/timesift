"""The checks an argument passes on its way in, shared by every entry point that takes one."""

from __future__ import annotations

import numpy as np


def whole_number(v, name: str, least: int) -> int:
    """One whole number of ``least`` or more, as R reads one: ``3.0`` is ``3`` there and is here.
    A boolean is not a count."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) \
            or not float(v).is_integer() or v < least:
        raise ValueError(f"`{name}` is one whole number of {least} or more, got {v!r}.")
    return int(v)


def real(v, name: str, *, least: float = -np.inf, above: float = -np.inf,
         below: float = np.inf, several: bool = False) -> np.ndarray:
    """The numbers an argument holds: finite and inside the bounds given, ``least`` belonging to
    the range and ``above`` and ``below`` lying outside it. ``several`` lets the argument hold more
    than one; without it the result has length one."""
    try:
        x = np.atleast_1d(np.asarray(v))
    except ValueError:
        x = np.empty(0, dtype=object)
    sized = x.ndim == 1 and (x.size > 0 if several else x.size == 1)
    if sized and x.dtype.kind in "iuf" and np.isfinite(x).all() \
            and ((x >= least) & (x > above) & (x < below)).all():
        return x.astype(np.float64)
    if np.isfinite(above) and np.isfinite(below):
        bounds = f" strictly between {above:g} and {below:g}"
    else:
        bounds = " and".join(
            ([f" of {least:g} or more"] if np.isfinite(least) else [])
            + ([f" above {above:g}"] if np.isfinite(above) else [])
            + ([f" below {below:g}"] if np.isfinite(below) else []))
    raise ValueError(f"`{name}` must be {'finite numbers' if several else 'one finite number'}"
                     f"{bounds}, got {v!r}.")
