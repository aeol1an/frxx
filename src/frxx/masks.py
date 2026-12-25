"""Shared exclusion flags. A zero mask word leaves data visible."""

import numpy as np


SNRH_THRESHOLD = 1 << 0
SNRV_THRESHOLD = 1 << 1
LEGACY_INVALID = 1 << 30
IQ_INVALID = 1 << 31
OUTSIDE_BND = 1 << 32

FRXX_BITS = (1 << 32) - 1
ALL_BITS = (1 << 64) - 1
FRXXV_BITS = ALL_BITS ^ FRXX_BITS

FLAGS = {
    "SNRH_THRESHOLD": SNRH_THRESHOLD,
    "SNRV_THRESHOLD": SNRV_THRESHOLD,
    "LEGACY_INVALID": LEGACY_INVALID,
    "IQ_INVALID": IQ_INVALID,
    "OUTSIDE_BND": OUTSIDE_BND,
}
MASK_ENCODING = {"dtype": "uint64", "_FillValue": None}


def flag_where(excluded, flag):
    """Return one flag where a NumPy or Dask predicate is true."""
    return np.where(excluded, np.uint64(flag), np.uint64(0))


def hidden(mask, bits=ALL_BITS):
    """Return the boolean exclusion predicate for the enabled bits."""
    return (mask & np.uint64(bits)) != 0


def apply_mask(data, mask, bits=ALL_BITS):
    """Apply enabled exclusions without modifying the backing data."""
    return data if mask is None else np.where(hidden(mask, bits), np.nan, data)


def legacy_flags(validity, flag):
    """Convert old True/1-is-valid masks without inferring a reason."""
    return flag_where(validity != 1, flag)


def as_flags(mask, legacy_flag):
    """Accept integer flags, with compatibility for old boolean setters."""
    if mask.dtype.kind == "b":
        return legacy_flags(mask, legacy_flag)
    if mask.dtype.kind not in "iu":
        raise TypeError("A mask must contain integer flags or legacy booleans.")
    return mask.astype(np.uint64, copy=False)


def mask_attrs(comment=""):
    return {
        "long_name": "data exclusion flags",
        "flag_masks": np.array(list(FLAGS.values()), dtype=np.uint64),
        "flag_meanings": " ".join(name.lower() for name in FLAGS),
        "comment": comment,
    }


def read_flags(field, legacy_flag):
    """Read a stored flags array or decode an old validity array lazily."""
    data = field.data
    return data if field.dtype == np.dtype("uint64") else legacy_flags(data, legacy_flag)
