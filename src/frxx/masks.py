"""Shared exclusion flags. A zero mask word leaves data visible."""

import numpy as np


SNRH_THRESHOLD = 1 << 0
SNRV_THRESHOLD = 1 << 1
IQ_INVALID = 1 << 31
OUTSIDE_BND = 1 << 32

FRXX_BITS = (1 << 32) - 1
ALL_BITS = (1 << 64) - 1
USER_MASK_OFFSET = 48
USER_MASK_COUNT = 16
FRXXV_BITS = ((1 << USER_MASK_OFFSET) - 1) ^ FRXX_BITS
USER_BITS = ALL_BITS ^ (FRXX_BITS | FRXXV_BITS)
DATA_BITS = FRXX_BITS | USER_BITS

_BUILTIN_FLAGS = {
    "SNRH_THRESHOLD": SNRH_THRESHOLD,
    "SNRV_THRESHOLD": SNRV_THRESHOLD,
    "IQ_INVALID": IQ_INVALID,
    "OUTSIDE_BND": OUTSIDE_BND,
}
FLAGS = _BUILTIN_FLAGS.copy()
MASK_ENCODING = {"dtype": "uint64", "_FillValue": None}


def user_flags(names):
    """Map configured names to their fixed user bit positions."""
    if len(names) != USER_MASK_COUNT:
        raise ValueError(f"Expected {USER_MASK_COUNT} user mask slots.")
    flags = {}
    for index, name in enumerate(names):
        if name is None:
            continue
        if not isinstance(name, str) or not name.isidentifier() or name != name.upper():
            raise ValueError(f"Invalid mask name {name!r}. Use an uppercase identifier.")
        if name in _BUILTIN_FLAGS or name in flags:
            raise ValueError(f"Mask name {name!r} is already assigned.")
        flags[name] = 1 << (USER_MASK_OFFSET + index)
    return flags


def configure(names):
    configured = user_flags(names)
    FLAGS.clear()
    FLAGS.update(_BUILTIN_FLAGS)
    FLAGS.update(configured)


def flag_where(excluded, flag):
    """Return one flag where a NumPy or Dask predicate is true."""
    return np.where(excluded, np.uint64(flag), np.uint64(0))


def hidden(mask, bits=ALL_BITS):
    """Return the boolean exclusion predicate for the enabled bits."""
    return (mask & np.uint64(bits)) != 0


def apply_mask(data, mask, bits=ALL_BITS):
    """Apply enabled exclusions without modifying the backing data."""
    return data if mask is None else np.where(hidden(mask, bits), np.nan, data)


def as_flags(mask):
    """Require a uint64 mask without copying its array."""
    if mask.dtype != np.dtype("uint64"):
        raise TypeError("A mask must contain uint64 flags.")
    return mask


def mask_attrs(comment=""):
    return {
        "long_name": "data exclusion flags",
        "flag_masks": np.array(list(FLAGS.values()), dtype=np.uint64),
        "flag_meanings": " ".join(name.lower() for name in FLAGS),
        "comment": comment,
    }
