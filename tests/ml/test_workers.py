"""Exercise the training pipeline across data loader workers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from numpy.testing import assert_, assert_equal
from PIL import Image
from torch.utils.data import DataLoader

from pixelcache import BucketBatchSampler, ImageDataset, ImageSample, ImageSize

if TYPE_CHECKING:
    from pathlib import Path


def _examples(root: Path) -> list[ImageSample]:
    samples = []
    for index in range(6):
        path = root / f"sample-{index}.png"
        pixels = np.tile(np.arange(96, dtype=np.uint8), (16, 1))
        Image.fromarray(pixels + index).save(path)
        samples.append(ImageSample(path=path, caption=str(index)))
    return samples


@pytest.mark.parametrize("compact", [False, True])
def test_persistent_workers_reproduce_the_requested_epoch(
    tmp_path: Path,
    *,
    compact: bool,
) -> None:
    """Reproduce serial crops and order across worker epochs."""
    dataset = ImageDataset(
        _examples(tmp_path),
        [ImageSize(height=16, width=16)],
        cache_dir=tmp_path / "cache",
        seed=19,
        random_crop=True,
        flip_probability=0.5,
        output_dtype=torch.uint8 if compact else torch.float32,
        include_mask=not compact,
    )
    sampler = BucketBatchSampler(dataset, batch_size=2, seed=47)
    workers = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
    )
    serial = DataLoader(dataset, batch_sampler=sampler, num_workers=0)
    epochs = []
    for epoch in (0, 1, 0):
        sampler.set_epoch(epoch)
        observed = {}
        for parallel, reference in zip(workers, serial, strict=True):
            assert_equal(parallel["caption"], reference["caption"])
            torch.testing.assert_close(
                parallel["image"], reference["image"], rtol=0, atol=0
            )
            if compact:
                assert_equal(parallel["image"].dtype, torch.uint8)
                assert_("mask" not in parallel)
            else:
                torch.testing.assert_close(
                    parallel["mask"], reference["mask"], rtol=0, atol=0
                )
            for caption, image in zip(
                parallel["caption"], parallel["image"], strict=True
            ):
                observed[caption] = image.numpy().tobytes()
        assert_equal(len(observed), len(dataset))
        epochs.append(observed)
    assert_(epochs[0] != epochs[1])
    assert_equal(epochs[0], epochs[2])


@pytest.mark.parametrize("mapped", [False, True])
def test_concurrent_writers_publish_one_reusable_entry(
    tmp_path: Path, *, mapped: bool
) -> None:
    """Publish one valid entry when several writers miss the same key."""
    sample = _examples(tmp_path)[0]
    sizes = [ImageSize(height=16, width=16)]
    cache = tmp_path / "cache"
    expected = ImageDataset([sample], sizes)[0]["image"]
    ready = Barrier(4, timeout=30)

    def read_cached() -> bytes:
        dataset = ImageDataset(
            [sample], sizes, cache_dir=cache, mmap_cache=mapped
        )
        ready.wait()
        return dataset[0]["image"].numpy().tobytes()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(read_cached) for _ in range(4)]
        for future in futures:
            assert_equal(future.result(), expected.numpy().tobytes())
    files = [path for path in cache.rglob("*") if path.is_file()]
    assert_equal(len(files), 1)
    fresh = ImageDataset([sample], sizes, cache_dir=cache, mmap_cache=mapped)
    torch.testing.assert_close(fresh[0]["image"], expected, rtol=0, atol=0)


def test_manual_shards_share_order_and_step_count(tmp_path: Path) -> None:
    """Keep distributed shards aligned even for partial batches."""
    dataset = ImageDataset(
        _examples(tmp_path), [ImageSize(height=16, width=16)]
    )
    global_batches = list(BucketBatchSampler(dataset, 2, shuffle=False))
    for drop_last in (False, True):
        ranks = [
            BucketBatchSampler(
                dataset,
                2,
                shuffle=False,
                rank=rank,
                world_size=2,
                drop_last=drop_last,
            )
            for rank in range(2)
        ]
        assert_(len(ranks[0]) == len(ranks[1]) == (1 if drop_last else 2))
        combined = [
            batch for step in zip(*ranks, strict=True) for batch in step
        ]
        expected = (
            global_batches[:2]
            if drop_last
            else [*global_batches, global_batches[0]]
        )
        assert_equal(combined, expected)
