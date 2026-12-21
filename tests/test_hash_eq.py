"""Hash stability, cache idempotence, eq short-circuit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy.testing import assert_, assert_equal
from PIL import Image

if TYPE_CHECKING:
    import numpy as np
    import torch
    from jaxtyping import Float, UInt8

from pixelcache import HashableDict, HashableImage, HashableList


def test_same_content_same_hash(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Match independent images with the same pixel content."""
    a = HashableImage(mid_rgb_np.copy())
    b = HashableImage(mid_rgb_np.copy())
    assert_equal(hash(a), hash(b))
    assert_equal(a, b)


def test_different_content_different_hash(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Detect a single changed byte in the image hash."""
    a = HashableImage(mid_rgb_np.copy())
    other = mid_rgb_np.copy()
    other[0, 0, 0] ^= 0xFF
    b = HashableImage(other)
    assert_(hash(a) != hash(b))
    assert_(a != b)


def test_different_shape_different_hash(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Include image dimensions in the content key."""
    a = HashableImage(mid_rgb_np.copy())
    # Trim to 128x128 to vary shape but keep dtype/mode.
    b = HashableImage(mid_rgb_np[:128, :128].copy())
    assert_(hash(a) != hash(b))


def test_hash_is_cached(mid_rgb_np: UInt8[np.ndarray, "256 256 3"]) -> None:
    """Read the cached hash after the underlying pixel buffer is closed."""
    img = HashableImage(Image.fromarray(mid_rgb_np))
    initial = hash(img)
    img.pil_view().close()
    assert_equal(hash(img), initial)


def test_eq_identity_shortcut(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Recognize the original object as equal to itself."""
    img = HashableImage(mid_rgb_np.copy())
    # `img == img` triggers PLR0124; call __eq__ directly to exercise
    # the identity short-circuit without disabling the lint.
    assert_(img.__eq__(img) is True)


def test_eq_returns_not_implemented_for_non_hashable_image(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Leave comparisons with unrelated objects to Python."""
    img = HashableImage(mid_rgb_np.copy())
    # eq with a foreign type should be False (Python's fallback when
    # NotImplemented is returned on both sides).
    assert_(img != 42)
    assert_(img != "not an image")


def test_torch_mode_hash_works(
    mid_rgb_tensor: Float[torch.Tensor, "1 3 256 256"],
) -> None:
    """Keep hash values stable for tensor-backed images."""
    img = HashableImage(mid_rgb_tensor)
    h1 = hash(img)
    h2 = hash(img)
    assert_equal(h1, h2)


class _Resource:
    """A value whose hash is available only while open."""

    closed: bool = False

    def __hash__(self) -> int:
        if self.closed:
            msg = "Cannot hash a closed resource"
            raise ValueError(msg)
        return id(self)


def test_collections_reuse_hashes_after_resource_closes() -> None:
    """Retain both collection hashes without reading their values again."""
    resource = _Resource()
    mapping = HashableDict({"item": resource})
    sequence = HashableList([resource])
    previous = hash(mapping), hash(sequence)
    resource.closed = True
    assert_equal((hash(mapping), hash(sequence)), previous)


def test_equivalent_dict_keys_ignore_insertion_order(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Look up an equivalent dictionary constructed in reverse order."""
    img = HashableImage(mid_rgb_np.copy())
    hd = HashableDict({"a": img, "b": 42})
    lookup = {hd: "original"}
    assert_equal(lookup[HashableDict({"b": 42, "a": img})], "original")


def test_hashable_dict_constructed_with_extra_key_differs(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """HashableDict is immutable, so 'add a key' = build a new dict.
    The new dict must hash to a different value.
    """
    img = HashableImage(mid_rgb_np.copy())
    hd = HashableDict({"a": img, "b": 42})
    merged = HashableDict({**hd.to_dict(), "c": "new"})
    assert_(hash(hd) != hash(merged))


def test_equivalent_list_keys(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Look up an equivalent list constructed from the same images."""
    img = HashableImage(mid_rgb_np.copy())
    hl = HashableList([img, img.to_gray()])
    lookup = {hl: "original"}
    assert_equal(lookup[HashableList([img, img.to_gray()])], "original")


def test_hashable_list_constructed_with_extra_item_differs(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """HashableList is immutable, so 'append' = build a new list.
    The new list must hash to a different value.
    """
    img = HashableImage(mid_rgb_np.copy())
    hl = HashableList([img])
    extended = HashableList([*hl.to_list(), img.to_gray()])
    assert_(hash(hl) != hash(extended))
