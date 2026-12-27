"""Numba turns our loops into machine code the first time they run, and keeps the result on disk.

The math is still written by us, pixel by pixel; this only makes it fast. The loops drop Python's lock.
"""
from __future__ import annotations

from numba import njit

# Lets the compiler reorder sums so it can handle many pixels at once. Infinity and NaN keep working.
_FAST = {"reassoc", "contract", "arcp", "nsz"}

compiled = njit(cache=True, nogil=True, fastmath=_FAST, error_model="numpy")
inlined = njit(cache=True, nogil=True, fastmath=_FAST, error_model="numpy", inline="always")
