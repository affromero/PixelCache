"""Behavioral tests for ML bucketing, EXIF/mask IO, dedup, and sampling."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from numpy.testing import assert_, assert_equal
from PIL import Image
from torch.utils.data import DataLoader

from pixelcache import (
    BucketBatchSampler,
    ImageDataset,
    ImageSample,
    ImageSize,
    SourceFileChangedError,
    choose_bucket,
    normalize_batch,
)
from pixelcache.ml.io import EXIF_ORIENTATION_TAG, read_image_header_size

if TYPE_CHECKING:
    from pathlib import Path


def _save_solid_png(
    path: Path,
    height: int,
    width: int,
    color: tuple[int, int, int],
) -> None:
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_choose_bucket_selects_nearest_log_aspect_with_stable_ties() -> None:
    """Resolve equal aspect ratio distances by bucket order."""
    portrait = ImageSize(height=64, width=32)
    landscape = ImageSize(height=32, width=64)
    square = ImageSize(height=48, width=48)

    assert_equal(
        choose_bucket(
            ImageSize(height=100, width=100),
            [portrait, landscape],
        ),
        0,
    )
    assert_equal(
        choose_bucket(
            ImageSize(height=100, width=100),
            [landscape, portrait],
        ),
        0,
    )
    assert_equal(
        choose_bucket(
            ImageSize(height=120, width=55),
            [landscape, square, portrait],
        ),
        2,
    )

    with pytest.raises(ValueError, match="non-empty"):
        choose_bucket(square, [])


def test_exif_orientation_swaps_header_and_keeps_image_mask_aligned(
    tmp_path: Path,
) -> None:
    # Stored pixels: height=20, width=40 with a bright top-left quadrant.
    # EXIF orientation 6 rotates 90 degrees clockwise -> oriented size (40, 20)
    # and the bright quadrant moves to the top-right.
    """Apply the image orientation to its mask before resizing."""
    raw_rgb = np.zeros((20, 40, 3), dtype=np.uint8)
    raw_rgb[:10, :20, :] = 255
    raw_mask = np.zeros((20, 40), dtype=np.uint8)
    raw_mask[:10, :20] = 255

    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = 6

    img_path = tmp_path / "oriented.jpg"
    mask_path = tmp_path / "oriented_mask.jpg"
    Image.fromarray(raw_rgb).save(
        img_path, quality=100, subsampling=0, exif=exif
    )
    Image.fromarray(raw_mask).save(
        mask_path, quality=100, subsampling=0, exif=exif
    )

    assert_equal(
        read_image_header_size(img_path), ImageSize(height=40, width=20)
    )
    assert_equal(
        read_image_header_size(mask_path), ImageSize(height=40, width=20)
    )

    buckets = [
        ImageSize(height=20, width=40),
        ImageSize(height=40, width=20),
    ]
    ds = ImageDataset(
        [ImageSample(path=img_path, caption="rot", mask_path=mask_path)],
        buckets,
    )
    assert_equal(ds.bucket_indices, (1,))
    item = ds[0]
    assert_equal(item["image"].shape, (3, 40, 20))
    assert_equal(item["mask"].shape, (1, 40, 20))
    assert_(item["has_mask"] is True)
    # After 90 deg CW rotation, bright region occupies rows 0..20, cols 10..20.
    assert_(float(item["image"][:, 2:18, 12:18].mean()) > 0.9)
    assert_(float(item["image"][:, 2:18, 2:8].mean()) < 0.1)
    assert_(bool(item["mask"][0, 2:18, 12:18].all()))
    assert_(not bool(item["mask"][0, 2:18, 2:8].any()))


@pytest.mark.parametrize("flip", [0.0, 1.0])
@pytest.mark.parametrize("mapped", [False, True])
def test_byte_images_share_cached_crops_and_skip_placeholder_masks(
    tmp_path: Path, flip: float, *, mapped: bool
) -> None:
    """Match float crops from the same cache without allocating dummy masks."""
    path = tmp_path / "gradient.png"
    rgb = np.arange(24 * 48 * 3).reshape(24, 48, 3).astype(np.uint8)
    Image.fromarray(rgb).save(path)
    samples = [ImageSample(path=path, caption=str(i)) for i in range(2)]
    buckets = [ImageSize(height=16, width=16)]
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="cache_dir"):
        ImageDataset(samples, buckets, mmap_cache=True)
    compact = ImageDataset(
        samples,
        buckets,
        cache_dir=cache,
        mmap_cache=mapped,
        random_crop=True,
        flip_probability=flip,
        output_dtype=torch.uint8,
        include_mask=False,
    )
    regular = ImageDataset(
        samples,
        buckets,
        cache_dir=cache,
        mmap_cache=mapped,
        random_crop=True,
        flip_probability=flip,
    )
    batch = next(iter(DataLoader(compact, batch_size=2)))
    original = next(iter(DataLoader(regular, batch_size=2)))
    assert_equal(len(list(cache.glob("*.pcmap" if mapped else "*.npz"))), 1)
    assert_("mask" not in batch)
    assert_(not batch["has_mask"].any())
    assert_equal(batch["caption"], original["caption"])
    assert_equal(batch["image"].dtype, torch.uint8)
    assert_equal(batch["image"].untyped_storage().nbytes(), 2 * 3 * 16 * 16)
    torch.testing.assert_close(batch["image"].float() / 255, original["image"])
    stats = (0.5, 0.5, 0.5)
    torch.testing.assert_close(
        normalize_batch(batch["image"], stats, stats),
        normalize_batch(original["image"], stats, stats),
    )


def test_byte_images_preserve_single_column_masks_when_flipped(
    tmp_path: Path,
) -> None:
    """Flip a one-column mask without losing its width dimension."""
    path = tmp_path / "single.png"
    Image.fromarray(np.array([[0], [255]], dtype=np.uint8)).save(path)
    samples = [ImageSample(path=path, mask_path=path, caption="line")]
    sizes = [ImageSize(height=2, width=1)]
    item = ImageDataset(
        samples, sizes, output_dtype=torch.uint8, flip_probability=1.0
    )[0]
    assert_(item["has_mask"])
    assert_equal(item["mask"].tolist(), [[[False], [True]]])
    torch.testing.assert_close(
        item["mask"], item["image"][:1] > 127, rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="include_mask"):
        ImageDataset(samples, sizes, include_mask=False)
    with pytest.raises(ValueError, match="output_dtype"):
        ImageDataset(samples, sizes, output_dtype=torch.int16)


def test_indexing_rejects_mismatched_mask_dimensions(tmp_path: Path) -> None:
    """Reject image and mask pairs with different source dimensions."""
    img_path = tmp_path / "img.png"
    mask_path = tmp_path / "mask.png"
    _save_solid_png(img_path, 24, 32, (10, 20, 30))
    Image.fromarray(np.zeros((20, 32), dtype=np.uint8)).save(mask_path)

    with pytest.raises(ValueError, match="Mask dimensions"):
        ImageDataset(
            [ImageSample(path=img_path, caption="bad", mask_path=mask_path)],
            [ImageSize(height=16, width=16)],
        )


def test_grayscale_rgba_and_8bit_mask_threshold(tmp_path: Path) -> None:
    """Convert grayscale and alpha images to RGB and threshold byte masks."""
    gray_path = tmp_path / "gray.png"
    rgba_path = tmp_path / "rgba.png"
    mask_path = tmp_path / "mask.png"

    gray_arr = np.full((16, 16), 100, dtype=np.uint8)
    Image.fromarray(gray_arr).save(gray_path)

    rgba_arr = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba_arr[..., 0] = 255
    rgba_arr[..., 3] = 128
    Image.fromarray(rgba_arr).save(rgba_path)

    mask_arr = np.full((16, 16), 127, dtype=np.uint8)
    mask_arr[:, 8:] = 128
    Image.fromarray(mask_arr).save(mask_path)

    buckets = [ImageSize(height=16, width=16)]
    ds = ImageDataset(
        [
            ImageSample(path=gray_path, caption="g", mask_path=mask_path),
            ImageSample(path=rgba_path, caption="a"),
        ],
        buckets,
    )

    gray_item = ds[0]
    assert_equal(gray_item["image"].shape, (3, 16, 16))
    assert_equal(gray_item["image"].dtype, torch.float32)
    torch.testing.assert_close(
        gray_item["image"],
        torch.full((3, 16, 16), 100.0 / 255.0),
    )
    assert_(gray_item["has_mask"] is True)
    assert_(not bool(gray_item["mask"][0, :, :8].any()))
    assert_(bool(gray_item["mask"][0, :, 8:].all()))

    rgba_item = ds[1]
    assert_equal(rgba_item["image"].shape, (3, 16, 16))
    assert_(float(rgba_item["image"][0].mean()) == pytest.approx(1.0))
    assert_(float(rgba_item["image"][1:].mean()) == pytest.approx(0.0))
    assert_(rgba_item["has_mask"] is False)
    assert_(bool(rgba_item["mask"].all()))


def test_exact_deduplication_preserves_distinct_captions_and_masks(
    tmp_path: Path,
) -> None:
    """Deduplicate only samples whose pixels, caption and mask all match."""
    img_one = tmp_path / "one.png"
    img_copy = tmp_path / "one_copy.png"
    mask_one = tmp_path / "m1.png"
    mask_copy = tmp_path / "m1_copy.png"
    mask_two = tmp_path / "m2.png"

    _save_solid_png(img_one, 16, 16, (50, 60, 70))
    img_copy.write_bytes(img_one.read_bytes())

    m1_arr = np.zeros((16, 16), dtype=np.uint8)
    m1_arr[:8, :] = 255
    Image.fromarray(m1_arr).save(mask_one)
    mask_copy.write_bytes(mask_one.read_bytes())

    m2_arr = np.zeros((16, 16), dtype=np.uint8)
    m2_arr[8:, :] = 255
    Image.fromarray(m2_arr).save(mask_two)

    samples = [
        ImageSample(path=img_one, caption="cat", mask_path=mask_one),
        ImageSample(path=img_copy, caption="cat", mask_path=mask_copy),
        ImageSample(path=img_copy, caption="dog", mask_path=mask_copy),
        ImageSample(path=img_one, caption="cat", mask_path=mask_two),
        ImageSample(path=img_one, caption="cat", mask_path=None),
    ]
    ds = ImageDataset(
        samples,
        [ImageSize(height=16, width=16)],
        deduplicate=True,
    )
    assert_equal(len(ds), 4)
    assert_equal([s.caption for s in ds.samples], ["cat", "dog", "cat", "cat"])


def test_live_source_mutation_raises_even_with_cache(tmp_path: Path) -> None:
    """Detect source edits before serving stale pixels."""
    img_path = tmp_path / "live.png"
    cache_dir = tmp_path / "cache"
    _save_solid_png(img_path, 16, 16, (10, 20, 30))

    ds = ImageDataset(
        [ImageSample(path=img_path, caption="live")],
        [ImageSize(height=16, width=16)],
        cache_dir=cache_dir,
    )
    _ = ds[0]

    # Overwrite with different file size so fingerprint changes reliably.
    _save_solid_png(img_path, 24, 24, (40, 50, 60))
    with pytest.raises(SourceFileChangedError):
        _ = ds[0]


def test_bucket_sampler_dataloader_collation_and_reproducibility(
    tmp_path: Path,
) -> None:
    """Reproduce bucket order across loaders for the same epoch."""
    samples: list[ImageSample] = []
    for idx in range(3):
        p = tmp_path / f"land_{idx}.png"
        _save_solid_png(p, 20, 40, (idx * 50, 10, 20))
        mask_p = tmp_path / f"land_mask_{idx}.png" if idx == 0 else None
        if mask_p is not None:
            Image.fromarray(
                np.full((20, 40), 255, dtype=np.uint8),
                mode="L",
            ).save(mask_p)
        samples.append(
            ImageSample(path=p, caption=f"land-{idx}", mask_path=mask_p)
        )

    for idx in range(2):
        p = tmp_path / f"port_{idx}.png"
        _save_solid_png(p, 40, 20, (10, idx * 80, 20))
        samples.append(ImageSample(path=p, caption=f"port-{idx}"))

    buckets = [
        ImageSize(height=16, width=24),
        ImageSize(height=24, width=16),
    ]
    ds = ImageDataset(
        samples,
        buckets,
        seed=7,
        random_crop=True,
        flip_probability=0.5,
    )

    torch.testing.assert_close(
        ds[0]["image"], ds[(0, 0)]["image"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        ds[0]["mask"], ds[(0, 0)]["mask"], rtol=0, atol=0
    )

    sampler_full = BucketBatchSampler(
        ds,
        batch_size=2,
        shuffle=True,
        drop_last=False,
        seed=13,
    )
    assert_equal(len(sampler_full), 3)

    sampler_drop = BucketBatchSampler(
        ds,
        batch_size=2,
        shuffle=True,
        drop_last=True,
        seed=13,
    )
    assert_equal(len(sampler_drop), 2)

    loader = DataLoader(ds, batch_sampler=sampler_full, num_workers=0)
    batches_e0_first = list(loader)

    # Mutate global RNGs; deterministic local RNG must be unaffected.
    random.seed(99999)
    np.random.seed(99999)
    torch.manual_seed(99999)
    batches_e0_second = list(loader)

    assert_(len(batches_e0_first) == len(batches_e0_second) == 3)
    for first_batch, second_batch in zip(
        batches_e0_first,
        batches_e0_second,
        strict=True,
    ):
        torch.testing.assert_close(
            first_batch["image"], second_batch["image"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            first_batch["mask"], second_batch["mask"], rtol=0, atol=0
        )
        assert_equal(first_batch["caption"], second_batch["caption"])
        torch.testing.assert_close(
            first_batch["has_mask"], second_batch["has_mask"], rtol=0, atol=0
        )
        assert_equal(first_batch["image"].dtype, torch.float32)
        assert_equal(first_batch["mask"].dtype, torch.bool)
        assert_(first_batch["image"].shape[-2:] in {(16, 24), (24, 16)})
        assert_equal(
            first_batch["mask"].shape[-2:], first_batch["image"].shape[-2:]
        )

    sampler_full.set_epoch(1)
    assert_equal(sampler_full.epoch, 1)
    epoch1_keys = list(sampler_full)
    assert_(all(pair[0] == 1 for batch in epoch1_keys for pair in batch))
