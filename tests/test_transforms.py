"""Behavioral tests for resize / to_rgb / to_gray / to_binary / crop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pixelcache import HashableImage, ImageSize, Points

if TYPE_CHECKING:
    from jaxtyping import UInt8


def test_resize_changes_size(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    img = HashableImage(mid_rgb_np.copy())
    resized = img.resize(ImageSize(height=128, width=128))
    assert resized.size() == ImageSize(height=128, width=128)


def test_resize_same_size_returns_same_object(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    img = HashableImage(mid_rgb_np.copy())
    same = img.resize(img.size())
    assert same is img


def test_to_gray_l_mode(mid_rgb_np: UInt8[np.ndarray, "256 256 3"]) -> None:
    img = HashableImage(mid_rgb_np.copy())
    gray = img.to_gray()
    assert gray.dtype() == "L"
    # Grayscale shape should be (h, w) — not raise as it used to for L mode.
    assert gray.shape == (mid_rgb_np.shape[0], mid_rgb_np.shape[1])


def test_to_binary(mid_rgb_np: UInt8[np.ndarray, "256 256 3"]) -> None:
    img = HashableImage(mid_rgb_np.copy())
    bin_img = img.to_binary(0.5)
    assert bin_img.is_binary()
    assert bin_img.dtype() == "1"


def test_to_rgb_idempotent_on_rgb(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    img = HashableImage(mid_rgb_np.copy())
    rgb = img.to_rgb()
    assert rgb.is_rgb()


def test_to_rgb_promotes_grayscale(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    gray = HashableImage(mid_rgb_np.copy()).to_gray()
    rgb = gray.to_rgb()
    assert rgb.is_rgb()
    assert rgb.size() == gray.size()


def test_downsample(mid_rgb_np: UInt8[np.ndarray, "256 256 3"]) -> None:
    img = HashableImage(mid_rgb_np.copy())
    down = img.downsample(2)
    expected = ImageSize(
        height=mid_rgb_np.shape[0] // 2,
        width=mid_rgb_np.shape[1] // 2,
    )
    assert down.size() == expected


def test_save_then_load_round_trip(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
    tmp_png_path: str,
) -> None:
    src = HashableImage(mid_rgb_np.copy())
    src.save(tmp_png_path)
    loaded = HashableImage(tmp_png_path)
    # Round-trip preserves shape (PNG is lossless for uint8).
    assert loaded.size() == src.size()
    # Values match exactly through PNG.
    assert np.array_equal(loaded.numpy(), src.numpy())


def test_crop_from_points_and_mask_share_margin_and_bounds() -> None:
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    image = HashableImage(pixels)
    points = Points(
        points=np.array([[4, 3], [13, 12]], dtype=np.float32),
        is_normalized=False,
        image_size=image.size(),
    )
    mask = points.to_mask()
    tight = image.crop_from_mask(mask, merge=True)
    padded = image.crop_from_points(points, 0.25, merge=True)
    assert np.array_equal(tight.numpy(), pixels[3:12, 4:13])
    assert np.array_equal(padded.numpy(), pixels[1:14, 2:15])
    assert padded == image.crop_from_mask(
        mask, margin=0.25, merge=True, normalized=True
    )


def test_square_mask_can_merge_disjoint_regions_with_margin() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[3:7, 4:8] = True
    mask[9:13, 10:14] = True
    image = HashableImage(mask)
    separate = image.mask2squaremask(0.0, verbose=False)
    merged = image.mask2squaremask(margin=0.25, merge=True)
    expected = np.zeros_like(mask)
    expected[1:14, 2:15] = True
    assert not separate.numpy()[7, 8]
    assert np.array_equal(merged.numpy(), expected)
