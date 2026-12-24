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
