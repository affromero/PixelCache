"""Behavioral tests for persistent ML preprocessing cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from klogr.path import path_open
from numpy.testing import assert_, assert_equal
from PIL import Image

from pixelcache import (
    CACHE_FORMAT_VERSION,
    CacheCorruptionError,
    CacheKey,
    ImageDataset,
    ImageSample,
    ImageSize,
    PreprocessedCache,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_rgb_png(path: Path, height: int, width: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _write_mask_png(path: Path, height: int, width: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = np.where(
        rng.random((height, width)) >= 0.5,
        np.uint8(255),
        np.uint8(0),
    )
    Image.fromarray(arr).save(path)


@pytest.mark.parametrize("mapped", [False, True])
def test_cache_hit_miss_and_uncached_produce_identical_tensors(
    tmp_path: Path,
    *,
    mapped: bool,
) -> None:
    """Compare the first cache write and subsequent read with a fresh decode."""
    img_path = tmp_path / "sample.png"
    mask_path = tmp_path / "sample_mask.png"
    cache_dir = tmp_path / "cache"
    _write_rgb_png(img_path, 37, 53, seed=11)
    _write_mask_png(mask_path, 37, 53, seed=12)

    buckets = [ImageSize(height=24, width=24)]
    sample = ImageSample(
        path=img_path,
        caption="first caption",
        mask_path=mask_path,
    )

    uncached_ds = ImageDataset([sample], buckets)
    cached_ds = ImageDataset(
        [sample], buckets, cache_dir=cache_dir, mmap_cache=mapped
    )

    uncached_item = uncached_ds[0]
    miss_item = cached_ds[0]
    cache_files = list(cache_dir.glob("*.pcmap" if mapped else "*.npz"))
    assert_equal(len(cache_files), 1)

    hit_item = cached_ds[0]

    torch.testing.assert_close(
        uncached_item["image"], miss_item["image"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        miss_item["image"], hit_item["image"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        uncached_item["mask"], miss_item["mask"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        miss_item["mask"], hit_item["mask"], rtol=0, atol=0
    )
    assert_(hit_item["has_mask"] is True)


def test_mapped_reads_are_private_and_detect_damaged_entries(
    tmp_path: Path,
) -> None:
    """Keep edits private and reject corrupt headers, lengths and payloads."""
    key = CacheKey(
        image_digest="a" * 64,
        mask_digest="b" * 64,
        target_height=8,
        target_width=12,
        cover_height=8,
        cover_width=12,
    )
    cache = PreprocessedCache(tmp_path, mmap_cache=True)
    image = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    mask = image[..., 0] > 100
    entry = cache.save(key, image, mask)
    assert_(PreprocessedCache(tmp_path).load(key) is None)
    first = cache.load(key)
    if first is None:
        msg = "Expected first to be present"
        raise AssertionError(msg)
    if first[1] is None:
        msg = "Expected first[1] to be present"
        raise AssertionError(msg)
    assert_equal(first[0].shape, image.shape)
    assert_equal(first[1].shape, mask.shape)
    torch.from_numpy(first[0]).zero_()
    first[1][:] = False
    second = cache.load(key)
    if second is None:
        msg = "Expected second to be present"
        raise AssertionError(msg)
    np.testing.assert_array_equal(second[0], image)
    np.testing.assert_array_equal(second[1], mask)
    del first, second
    with path_open(entry, "rb") as handle:
        original = handle.read()
    for damaged in (
        original[:-1],
        original + b"x",
        b"x" + original[1:],
        original[:-1] + b"x",
    ):
        with path_open(entry, "wb") as handle:
            handle.write(damaged)
        with pytest.raises(CacheCorruptionError):
            cache.load(key)


def test_cache_key_ignores_caption_and_invalidates_on_inputs(
    tmp_path: Path,
) -> None:
    """Reuse captions but distinguish different content, masks and sizes."""
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    mask_a = tmp_path / "mask_a.png"
    mask_b = tmp_path / "mask_b.png"
    cache_dir = tmp_path / "cache"
    _write_rgb_png(img_a, 32, 48, seed=1)
    _write_rgb_png(img_b, 32, 48, seed=2)
    _write_mask_png(mask_a, 32, 48, seed=3)
    _write_mask_png(mask_b, 32, 48, seed=4)

    bucket_small = [ImageSize(height=16, width=16)]
    bucket_large = [ImageSize(height=20, width=20)]

    ds_caption_one = ImageDataset(
        [ImageSample(path=img_a, caption="alpha", mask_path=mask_a)],
        bucket_small,
        cache_dir=cache_dir,
    )
    ds_caption_two = ImageDataset(
        [ImageSample(path=img_a, caption="beta", mask_path=mask_a)],
        bucket_small,
        cache_dir=cache_dir,
    )
    item_one = ds_caption_one[0]
    item_two = ds_caption_two[0]
    assert_equal(len(list(cache_dir.glob("*.npz"))), 1)
    torch.testing.assert_close(
        item_one["image"], item_two["image"], rtol=0, atol=0
    )
    assert_equal(item_one["caption"], "alpha")
    assert_equal(item_two["caption"], "beta")

    ds_new_image = ImageDataset(
        [ImageSample(path=img_b, caption="alpha", mask_path=mask_a)],
        bucket_small,
        cache_dir=cache_dir,
    )
    _ = ds_new_image[0]
    assert_equal(len(list(cache_dir.glob("*.npz"))), 2)

    ds_new_mask = ImageDataset(
        [ImageSample(path=img_a, caption="alpha", mask_path=mask_b)],
        bucket_small,
        cache_dir=cache_dir,
    )
    _ = ds_new_mask[0]
    assert_equal(len(list(cache_dir.glob("*.npz"))), 3)

    ds_new_bucket = ImageDataset(
        [ImageSample(path=img_a, caption="alpha", mask_path=mask_a)],
        bucket_large,
        cache_dir=cache_dir,
    )
    _ = ds_new_bucket[0]
    assert_equal(len(list(cache_dir.glob("*.npz"))), 4)


def test_cache_version_invalidates_previous_entries(tmp_path: Path) -> None:
    """Keep incompatible versions in separate cache entries."""
    cache_v1 = PreprocessedCache(tmp_path / "cache", version=1)
    cache_v2 = PreprocessedCache(tmp_path / "cache", version=2)
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    key_v1 = CacheKey(
        version=CACHE_FORMAT_VERSION,
        image_digest="a" * 64,
        mask_digest=None,
        target_height=16,
        target_width=16,
        cover_height=16,
        cover_width=16,
    )
    key_v2 = CacheKey(
        version=2,
        image_digest="a" * 64,
        mask_digest=None,
        target_height=16,
        target_width=16,
        cover_height=16,
        cover_width=16,
    )
    cache_v1.save(key_v1, image)
    if cache_v1.load(key_v1) is None:
        msg = "Expected cache_v1.load(key_v1) to be present"
        raise AssertionError(msg)
    assert_(cache_v2.load(key_v2) is None)


def test_cache_rejects_corrupt_mismatched_and_pickled_entries(
    tmp_path: Path,
) -> None:
    """Reject malformed data before exposing pixels to the caller."""
    cache = PreprocessedCache(tmp_path / "cache")
    key = CacheKey(
        image_digest="b" * 64,
        mask_digest="c" * 64,
        target_height=8,
        target_width=8,
        cover_height=8,
        cover_width=12,
    )
    entry = cache.entry_path(key)

    entry.write_bytes(b"not a zip archive")
    with pytest.raises(CacheCorruptionError):
        cache.load(key)

    with entry.open("wb") as handle:
        np.save(handle, np.zeros((8, 12, 3), dtype=np.uint8))
    with pytest.raises(CacheCorruptionError, match="not an npz"):
        cache.load(key)

    with entry.open("wb") as handle:
        np.savez(
            handle,
            image=np.zeros((8, 12, 3), dtype=np.float32),
            has_mask=np.ones((), dtype=np.bool_),
            mask=np.ones((8, 12), dtype=np.bool_),
        )
    with pytest.raises(CacheCorruptionError, match="Invalid image array"):
        cache.load(key)

    with entry.open("wb") as handle:
        np.savez(
            handle,
            image=np.zeros((8, 10, 3), dtype=np.uint8),
            has_mask=np.ones((), dtype=np.bool_),
            mask=np.ones((8, 12), dtype=np.bool_),
        )
    with pytest.raises(CacheCorruptionError, match="Invalid image array"):
        cache.load(key)

    with entry.open("wb") as handle:
        np.savez(
            handle,
            image=np.zeros((8, 12, 3), dtype=np.uint8),
            has_mask=np.ones((), dtype=np.bool_),
        )
    with pytest.raises(CacheCorruptionError, match="missing mask"):
        cache.load(key)

    obj_arr = np.array([{"bad": 1}], dtype=object)
    with entry.open("wb") as handle:
        np.savez(
            handle,
            image=obj_arr,
            has_mask=np.ones((), dtype=np.bool_),
            mask=np.ones((8, 12), dtype=np.bool_),
        )
    with pytest.raises(CacheCorruptionError):
        cache.load(key)
