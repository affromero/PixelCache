"""Regression tests for mask operations and caching."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import cv2
import numpy as np
from klogr.path import path_write_text
from numpy.testing import assert_, assert_equal

from pixelcache import HashableImage, pseudo_hash
from pixelcache.ml.io import sha256_file
from pixelcache.tools import mask as mask_tools
from pixelcache.tools.cache import lru_cache, sha256sum

if TYPE_CHECKING:
    from pathlib import Path

    from jaxtyping import UInt8


def test_pseudo_hash_preserves_labels_and_random_state() -> None:
    """Keep labels stable without reseeding the caller's generator."""
    state = random.getstate()
    assert_equal(pseudo_hash(42), "OhbVrp")
    assert_equal(pseudo_hash(42, length=3), "Ohb")
    assert_equal(pseudo_hash(0), "yWAcqG")
    assert_equal(pseudo_hash(-15, 10), "naHVckpbdZ")
    assert_equal(pseudo_hash(2**32, 10), "hwAbbNZWvI")
    assert_equal(pseudo_hash(7, 0), "")
    assert_equal(random.getstate(), state)


def test_short_digest_matches_dataset_digest(tmp_path: Path) -> None:
    """Hash files consistently across the image and dataset helpers."""
    path = tmp_path / "sample.txt"
    path_write_text(path, "abc")
    assert_equal(sha256sum(str(path)), "ba7816bf")
    assert_equal(sha256sum(str(path)), sha256_file(path)[:8])


def test_morphology_ex_dilate(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Preserve foreground coverage when dilating a binary mask."""
    mask = HashableImage(mid_rgb_np.copy()).to_binary(0.5)
    kernel = np.ones((3, 3), dtype=np.float32)
    dilated = mask.morphology_ex("dilate", kernel)
    op = cv2.morphologyEx.__name__
    assert_equal(getattr(mask, op)("dilate", kernel).numpy(), dilated.numpy())
    assert_equal(
        getattr(mask_tools, op)(mask.numpy(), cv2.MORPH_DILATE, kernel),
        dilated.numpy(),
    )
    assert_(dilated.numpy().sum() >= mask.numpy().sum())


def test_logical_or_reduce_idempotent(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Leave a mask unchanged when the other operands are empty."""
    a = HashableImage(mid_rgb_np.copy()).to_binary(0.5)
    out = a.logical_or_reduce([])
    assert_equal(out, a)


def test_logical_or_reduce_union(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Cover both input masks after combining them."""
    a = HashableImage(mid_rgb_np.copy()).to_binary(0.3)
    b = HashableImage(mid_rgb_np.copy()).to_binary(0.7)
    merged = a.logical_or_reduce([b])
    # Union is a superset of either operand.
    assert_(merged.numpy().sum() >= a.numpy().sum())
    assert_(merged.numpy().sum() >= b.numpy().sum())


def test_cached_function_accepts_multiple_argument_types() -> None:
    """Cache by positional and keyword arguments together."""

    @lru_cache(maxsize=4)
    def make_label(index: int, *, name: str) -> list[str]:
        return [name, str(index)]

    original = make_label(1, name="image")
    assert_(make_label(1, name="image") is original)
    assert_equal(make_label(2, name="mask"), ["mask", "2"])
