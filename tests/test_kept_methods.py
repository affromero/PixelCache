"""Regression tests for mask operations and caching."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pixelcache import HashableImage
from pixelcache.tools.cache import lru_cache

if TYPE_CHECKING:
    from jaxtyping import UInt8


def test_morphology_ex_dilate(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    mask = HashableImage(mid_rgb_np.copy()).to_binary(0.5)
    kernel = np.ones((3, 3), dtype=np.float32)
    dilated = mask.morphologyEx("dilate", kernel)
    # Dilation can only add pixels — sum should be >= original.
    assert dilated.numpy().sum() >= mask.numpy().sum()


def test_logical_or_reduce_idempotent(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    a = HashableImage(mid_rgb_np.copy()).to_binary(0.5)
    out = a.logical_or_reduce([])
    assert out == a


def test_logical_or_reduce_union(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    a = HashableImage(mid_rgb_np.copy()).to_binary(0.3)
    b = HashableImage(mid_rgb_np.copy()).to_binary(0.7)
    merged = a.logical_or_reduce([b])
    # Union is a superset of either operand.
    assert merged.numpy().sum() >= a.numpy().sum()
    assert merged.numpy().sum() >= b.numpy().sum()


def test_cached_function_accepts_multiple_argument_types() -> None:
    @lru_cache(maxsize=4)
    def make_label(index: int, *, name: str) -> list[str]:
        return [name, str(index)]

    original = make_label(1, name="image")
    assert make_label(1, name="image") is original
    assert make_label(2, name="mask") == ["mask", "2"]
