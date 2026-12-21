"""Behavioral tests for resize / to_rgb / to_gray / to_binary / crop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from matplotlib import colormaps

from pixelcache import HashableImage, ImageSize, Points
from pixelcache.tools.mask import mask_iou, remove_disconnected_regions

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


@pytest.mark.parametrize("count", [1, 3, 8, 16])
def test_mask_overlap_matches_pairwise_counts(count: int) -> None:
    rng = np.random.default_rng(23)
    first = rng.random((1, count, 7, 11)) > 0.6
    second = rng.random(first.shape) > 0.7
    first[0, 0] = False
    second[0, 0] = False
    other = second.swapaxes(0, 1)
    overlap = np.logical_and(first, other).sum(axis=(2, 3))
    union = np.logical_or(first, other).sum(axis=(2, 3))
    expected = overlap / np.maximum(union, 1)
    assert np.array_equal(mask_iou(first, second), expected)
    assert np.array_equal(
        mask_iou(first, second, just_intersection=True), overlap
    )
    a = torch.from_numpy(first)
    b = torch.from_numpy(second)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        scores = mask_iou(a, b)
        counts = mask_iou(a, b, just_intersection=True)
    torch.testing.assert_close(scores, torch.from_numpy(expected).float())
    torch.testing.assert_close(counts, torch.from_numpy(overlap).float())


def test_intersection_counts_survive_mixed_precision() -> None:
    masks = torch.ones((1, 8, 17, 17), dtype=torch.bool)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        counts = mask_iou(masks, masks, just_intersection=True)
    assert torch.equal(counts, torch.full((8, 8), 289.0))


def test_region_filter_preserves_single_item_batch() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:10, 2:10] = True
    mask[18, 18] = True
    filtered = remove_disconnected_regions([mask], 0.01)
    assert isinstance(filtered, list)
    assert filtered[0].shape == mask.shape
    assert not filtered[0][18, 18]
    assert filtered[0][3, 3]
    assert np.array_equal(remove_disconnected_regions(mask, 0.01), filtered[0])
    assert len(remove_disconnected_regions([mask, mask])) == 2


def test_palette_maps_each_intensity_and_rejects_color() -> None:
    values = np.arange(256, dtype=np.uint8).reshape(16, 16)
    image = HashableImage(values)
    custom = np.stack(
        [values.ravel(), 255 - values.ravel(), values.ravel()], axis=1
    )
    assert np.array_equal(image.apply_palette(custom).numpy(), custom[values])
    colors = np.asarray(colormaps["viridis"](range(256)))
    expected = (colors[:, :3] * 255).astype(np.uint8)
    assert np.array_equal(
        image.apply_palette("viridis").numpy(), expected[values]
    )
    with pytest.raises(ValueError, match="grayscale"):
        image.apply_palette(custom).apply_palette("viridis")


def test_tensor_arithmetic_leaves_inputs_unchanged() -> None:
    data = torch.full((1, 3, 8, 8), 0.25)
    left = HashableImage(data)
    right = HashableImage(data * 2)
    assert torch.equal((left + right).tensor(), data * 3)
    assert torch.equal((right - left).tensor(), data)
    assert torch.equal((left * 2).tensor(), data * 2)
    assert torch.equal((right / 2).tensor(), data)
    assert torch.equal(left.tensor(), data)
    assert torch.equal(right.tensor(), data * 2)
