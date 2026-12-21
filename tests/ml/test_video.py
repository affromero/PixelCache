"""Tests for OpenCV video clip decoding, `VideoDataset`, and batch ops."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch
from beartype import beartype
from jaxtyping import TypeCheckError, UInt8, jaxtyped
from klogr.path import path_open
from numpy.testing import assert_, assert_array_equal, assert_equal
from pydantic import ValidationError
from torch.utils.data import DataLoader

from pixelcache import BucketBatchSampler, prepare_vae_batch
from pixelcache.ml.cache import CacheCorruptionError
from pixelcache.ml.decode import decode_clip
from pixelcache.ml.io import SourceFileChangedError
from pixelcache.ml.video import (
    VideoDataset,
    VideoSample,
    read_clip,
    resize_crop_video_batch,
)
from pixelcache.tools.image import ImageSize


@jaxtyped(typechecker=beartype)
def _write_mjpg_video(
    path: Path,
    frames_rgb: list[UInt8[np.ndarray, "h w 3"]],
    *,
    fps: float = 10.0,
) -> Path:
    height, width = frames_rgb[0].shape[:2]
    fourcc = cv2.VideoWriter.fourcc("M", "J", "P", "G")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        msg = f"Failed to open VideoWriter for {path}"
        raise RuntimeError(msg)
    try:
        for frame in frames_rgb:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()
    return path


@jaxtyped(typechecker=beartype)
def _make_indexed_rgb_frames(
    count: int,
    *,
    height: int = 32,
    width: int = 48,
) -> list[UInt8[np.ndarray, "h w 3"]]:
    frames: list[UInt8[np.ndarray, "h w 3"]] = []
    for idx in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = min(255, 25 + idx * 20)
        frame[:, :, 1] = 20
        frame[:, :, 2] = max(0, 230 - idx * 20)
        frames.append(frame)
    return frames


@jaxtyped(typechecker=beartype)
def _make_half_split_frames(
    count: int,
    *,
    height: int = 32,
    width: int = 48,
) -> tuple[list[UInt8[np.ndarray, "h w 3"]], list[UInt8[np.ndarray, "h w 3"]]]:
    video_frames: list[UInt8[np.ndarray, "h w 3"]] = []
    mask_frames: list[UInt8[np.ndarray, "h w 3"]] = []
    mid = width // 2
    for idx in range(count):
        vid = np.zeros((height, width, 3), dtype=np.uint8)
        vid[:, :mid, 0] = 240
        vid[:, mid:, 2] = 240
        vid[:, :, 1] = min(255, 20 + idx * 15)
        video_frames.append(vid)

        msk = np.zeros((height, width, 3), dtype=np.uint8)
        msk[:, :mid, :] = 240
        msk[:, mid:, :] = 15
        mask_frames.append(msk)
    return video_frames, mask_frames


def test_read_clip_rgb_channel_order_and_stride(tmp_path: Path) -> None:
    """Sample the requested frames in RGB order."""
    frames = _make_indexed_rgb_frames(10, height=24, width=32)
    video_path = _write_mjpg_video(tmp_path / "rgb.avi", frames)

    clip = read_clip(video_path, start_frame=2, clip_length=3, frame_stride=2)

    assert_equal(clip.device.type, "cpu")
    assert_equal(clip.dtype, torch.float32)
    assert_equal(clip.shape, (3, 3, 24, 32))
    assert_(float(clip.min()) >= 0.0)
    assert_(float(clip.max()) <= 1.0)

    expected_indices = (2, 4, 6)
    for slot, frame_idx in enumerate(expected_indices):
        expected_r = (25 + frame_idx * 20) / 255.0
        expected_b = (230 - frame_idx * 20) / 255.0
        mean_r = float(clip[slot, 0].mean())
        mean_g = float(clip[slot, 1].mean())
        mean_b = float(clip[slot, 2].mean())
        assert_(abs(mean_r - expected_r) < 0.05)
        assert_(abs(mean_g - (20 / 255.0)) < 0.05)
        assert_(abs(mean_b - expected_b) < 0.05)


def test_open_decoder_rejects_cpu_fallback_and_malformed_batches() -> None:
    """Reject invalid decoder output and unexpected CPU decoding."""
    decoder = MagicMock(get_frames_at=MagicMock())
    decoder.__len__.return_value = 10
    decoder.cpu_fallback = True
    with pytest.raises(RuntimeError, match="CPU fallback"):
        read_clip(decoder, clip_length=2)
    decoder.cpu_fallback = False
    for pixels in (
        torch.zeros((2, 3, 4, 4)),
        torch.zeros((1, 3, 4, 4), dtype=torch.uint8),
        torch.zeros((2, 4, 4, 3), dtype=torch.uint8),
    ):
        decoder.get_frames_at.return_value = SimpleNamespace(data=pixels)
        with pytest.raises(ValueError, match="uint8 TCHW"):
            read_clip(decoder, clip_length=2)
    with pytest.raises(ValueError, match="decoder_threads"):
        read_clip(decoder, clip_length=2, decoder_threads=2)
    with pytest.raises(ValueError, match="exceeds frame count"):
        read_clip(decoder, start_frame=8, clip_length=2, frame_stride=2)
    decoder.get_frames_at.side_effect = RuntimeError("decode error")
    with pytest.raises(RuntimeError, match="decode error"):
        read_clip(decoder, clip_length=2)


def test_torchcodec_decoder_reads_multiple_windows(tmp_path: Path) -> None:
    """Reuse an open decoder across distinct frame ranges."""
    decoders = pytest.importorskip("torchcodec.decoders")
    path = _write_mjpg_video(
        tmp_path / "clip.avi", _make_indexed_rgb_frames(10)
    )
    decoder = decoders.VideoDecoder(path, device="cpu")
    for start in (4, 0, 1):
        expected = decoder[start : start + 6 : 2]
        actual = read_clip(
            decoder,
            start_frame=start,
            clip_length=3,
            frame_stride=2,
            output_dtype=torch.uint8,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            read_clip(
                decoder, start_frame=start, clip_length=3, frame_stride=2
            ),
            expected.float() / 255,
        )


def test_read_clip_bounds_and_invalid_args(tmp_path: Path) -> None:
    """Reject invalid clip positions and sampling intervals."""
    video_path = _write_mjpg_video(
        tmp_path / "short.avi",
        _make_indexed_rgb_frames(5),
    )

    with pytest.raises(ValueError, match="exceeds frame count"):
        read_clip(video_path, start_frame=2, clip_length=3, frame_stride=2)
    with pytest.raises(ValueError, match="start_frame"):
        read_clip(video_path, start_frame=-1, clip_length=2)
    with pytest.raises(ValueError, match="clip_length"):
        read_clip(video_path, start_frame=0, clip_length=0)
    with pytest.raises(ValueError, match="frame_stride"):
        read_clip(video_path, start_frame=0, clip_length=2, frame_stride=0)
    with pytest.raises(FileNotFoundError):
        read_clip(tmp_path / "missing.avi", clip_length=2)


def test_video_sample_validation(tmp_path: Path) -> None:
    """Validate video metadata before decoding any frames."""
    sample = VideoSample(path=tmp_path / "a.avi", caption="ok", start_frame=0)
    assert_equal(sample.start_frame, 0)

    with pytest.raises(ValidationError):
        VideoSample(path=tmp_path / "a.avi", start_frame=-1)
    with pytest.raises(ValidationError):
        VideoSample(path=tmp_path / "a.avi", start_frame=True)


def test_dataset_start_modes_and_reproducibility(tmp_path: Path) -> None:
    """Reproduce sampled windows for the same seed, item and epoch."""
    video_path = _write_mjpg_video(
        tmp_path / "ten.avi",
        _make_indexed_rgb_frames(10),
    )
    buckets = [ImageSize(height=24, width=36)]

    center_ds = VideoDataset(
        [VideoSample(path=video_path, caption="center")],
        buckets,
        clip_length=3,
        frame_stride=2,
    )
    center_item = center_ds[0]
    assert_equal(center_item["video"].shape, (3, 3, 24, 36))
    assert_equal(center_item["mask"].shape, (3, 1, 24, 36))
    assert_equal(center_item["mask"].dtype, torch.bool)
    assert_(bool(center_item["mask"].all()))
    assert_(center_item["has_mask"] is False)
    assert_equal(center_item["caption"], "center")
    assert_equal(center_item["frame_indices"].dtype, torch.int64)
    assert_equal(center_item["frame_indices"].tolist(), [2, 4, 6])

    explicit_ds = VideoDataset(
        [VideoSample(path=video_path, start_frame=1)],
        buckets,
        clip_length=3,
        frame_stride=2,
        random_start=True,
        seed=7,
    )
    assert_equal(explicit_ds[(0, 0)]["frame_indices"].tolist(), [1, 3, 5])
    assert_equal(explicit_ds[(5, 0)]["frame_indices"].tolist(), [1, 3, 5])

    random_ds = VideoDataset(
        [VideoSample(path=video_path)],
        buckets,
        clip_length=2,
        frame_stride=1,
        random_start=True,
        seed=42,
    )
    torch.testing.assert_close(
        random_ds[(3, 0)]["frame_indices"],
        random_ds[(3, 0)]["frame_indices"],
        rtol=0,
        atol=0,
    )
    starts = {int(random_ds[(ep, 0)]["frame_indices"][0]) for ep in range(12)}
    assert_(len(starts) > 1)


def test_dataset_masks_flip_alignment_and_validation(tmp_path: Path) -> None:
    """Flip masks with the RGB clip and reject incompatible masks."""
    vid_frames, mask_frames = _make_half_split_frames(6, height=32, width=48)
    video_path = _write_mjpg_video(
        tmp_path / "split.avi", vid_frames, fps=10.0
    )
    mask_path = _write_mjpg_video(tmp_path / "mask.avi", mask_frames, fps=10.0)
    buckets = [ImageSize(height=32, width=48)]

    unflipped = VideoDataset(
        [VideoSample(path=video_path, mask_path=mask_path, start_frame=0)],
        buckets,
        clip_length=3,
        flip_probability=0.0,
    )[0]
    flipped = VideoDataset(
        [VideoSample(path=video_path, mask_path=mask_path, start_frame=0)],
        buckets,
        clip_length=3,
        flip_probability=1.0,
    )[0]

    assert_(unflipped["has_mask"] is True)
    assert_(bool(unflipped["mask"][:, :, :, :20].all()))
    assert_(not bool(unflipped["mask"][:, :, :, 28:].any()))
    assert_(float(unflipped["video"][:, 0, :, :20].mean()) > 0.8)

    assert_(bool(flipped["mask"][:, :, :, 28:].all()))
    assert_(not bool(flipped["mask"][:, :, :, :20].any()))
    assert_(float(flipped["video"][:, 0, :, 28:].mean()) > 0.8)

    crop_item = VideoDataset(
        [VideoSample(path=video_path, mask_path=mask_path, start_frame=0)],
        [ImageSize(height=32, width=32)],
        clip_length=3,
        random_crop=True,
        seed=11,
    )[(1, 0)]
    assert_equal(crop_item["video"].shape, (3, 3, 32, 32))
    torch.testing.assert_close(
        crop_item["mask"][0], crop_item["mask"][1], rtol=0, atol=0
    )
    torch.testing.assert_close(
        crop_item["mask"][0], crop_item["mask"][2], rtol=0, atol=0
    )

    wrong_size = _write_mjpg_video(
        tmp_path / "wrong_size.avi",
        _make_indexed_rgb_frames(6, height=24, width=48),
        fps=10.0,
    )
    wrong_count = _write_mjpg_video(
        tmp_path / "wrong_count.avi",
        _make_indexed_rgb_frames(5, height=32, width=48),
        fps=10.0,
    )
    wrong_fps = _write_mjpg_video(
        tmp_path / "wrong_fps.avi",
        _make_indexed_rgb_frames(6, height=32, width=48),
        fps=24.0,
    )

    with pytest.raises(ValueError, match="size"):
        VideoDataset(
            [VideoSample(path=video_path, mask_path=wrong_size)],
            buckets,
            clip_length=3,
        )
    with pytest.raises(ValueError, match="frame count"):
        VideoDataset(
            [VideoSample(path=video_path, mask_path=wrong_count)],
            buckets,
            clip_length=3,
        )
    with pytest.raises(ValueError, match="FPS"):
        VideoDataset(
            [VideoSample(path=video_path, mask_path=wrong_fps)],
            buckets,
            clip_length=3,
        )


def test_dataset_buckets_dedup_and_short_rejection(tmp_path: Path) -> None:
    """Group by aspect ratio and reject clips shorter than the smallest bucket."""
    land = _write_mjpg_video(
        tmp_path / "land.avi",
        _make_indexed_rgb_frames(6, height=24, width=48),
    )
    port = _write_mjpg_video(
        tmp_path / "port.avi",
        _make_indexed_rgb_frames(6, height=48, width=24),
    )
    buckets = [
        ImageSize(height=24, width=48),
        ImageSize(height=48, width=24),
    ]

    ds = VideoDataset(
        [
            VideoSample(path=land, caption="a", start_frame=0),
            VideoSample(path=land, caption="a", start_frame=0),
            VideoSample(path=land, caption="a", start_frame=1),
            VideoSample(path=port, caption="b", start_frame=0),
        ],
        buckets,
        clip_length=3,
        deduplicate=True,
    )
    assert_equal(len(ds), 3)
    assert_equal(ds.bucket_indices, (0, 0, 1))

    with pytest.raises(ValueError, match="fewer than required span"):
        VideoDataset([VideoSample(path=land)], buckets, clip_length=7)


def test_mapped_clips_preserve_masks_and_reject_swapped_windows(
    tmp_path: Path,
) -> None:
    """Keep masks aligned and detect cached clips with swapped frame indices."""
    frames, masks = _make_half_split_frames(10)
    path = _write_mjpg_video(tmp_path / "sample.avi", frames)
    mask = _write_mjpg_video(tmp_path / "mask.avi", masks)
    samples = [
        VideoSample(path=path, mask_path=mask, start_frame=i) for i in (0, 1)
    ]
    sizes = [ImageSize(height=24, width=24)]
    with pytest.raises(ValueError, match="cache_dir"):
        VideoDataset(samples, sizes, clip_length=5, mmap_cache=True)
    reference = VideoDataset(
        samples,
        sizes,
        clip_length=5,
        output_dtype=torch.uint8,
        random_crop=True,
        flip_probability=0.5,
    )
    mapped = VideoDataset(
        samples,
        sizes,
        clip_length=5,
        output_dtype=torch.uint8,
        random_crop=True,
        flip_probability=0.5,
        cache_dir=tmp_path,
        mmap_cache=True,
    )
    _ = mapped[0]
    first = next(tmp_path.glob("*.pcmap"))
    for epoch in range(3):
        for index in range(2):
            expected = reference[epoch, index]
            actual = mapped[epoch, index]
            torch.testing.assert_close(
                actual["video"], expected["video"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                actual["mask"], expected["mask"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                actual["frame_indices"],
                expected["frame_indices"],
                rtol=0,
                atol=0,
            )
    del actual
    (second,) = set(tmp_path.glob("*.pcmap")) - {first}
    with path_open(first, "rb") as source, path_open(second, "wb") as target:
        target.write(source.read())
    with pytest.raises(CacheCorruptionError, match="header"):
        _ = mapped[1]


def test_dataset_cache_isolation_corruption_and_live_change(
    tmp_path: Path,
) -> None:
    """Distinguish windows and reject corruption or changed source files."""
    video_path = _write_mjpg_video(
        tmp_path / "cached.avi",
        _make_indexed_rgb_frames(8, height=32, width=48),
    )
    cache_dir = tmp_path / "cache"
    buckets = [ImageSize(height=24, width=36)]

    with pytest.raises(ValueError, match="random_start=True"):
        VideoDataset(
            [VideoSample(path=video_path)],
            buckets,
            clip_length=3,
            random_start=True,
            cache_dir=cache_dir,
        )

    ds = VideoDataset(
        [
            VideoSample(path=video_path, start_frame=0),
            VideoSample(path=video_path, start_frame=2),
        ],
        buckets,
        clip_length=3,
        cache_dir=cache_dir,
    )
    first_a = ds[0]
    path_a = next(cache_dir.glob("*.npz"))
    first_b = ds[1]
    npz_files = sorted(cache_dir.glob("*.npz"))
    assert_equal(len(npz_files), 2)

    second_a = ds[0]
    torch.testing.assert_close(
        first_a["video"], second_a["video"], rtol=0, atol=0
    )
    assert_(not torch.equal(first_a["video"], first_b["video"]))

    path_a.write_bytes(b"not-an-npz-archive")
    with pytest.raises(CacheCorruptionError):
        _ = ds[0]
    path_a.unlink()

    _write_mjpg_video(
        video_path,
        _make_indexed_rgb_frames(9, height=32, width=48),
    )
    with pytest.raises(SourceFileChangedError):
        _ = ds[1]


@pytest.mark.parametrize("budget", [1, 2 * 32 * 48 * 4])
def test_chunked_resize_keeps_rgb_and_mask_in_sync(
    tmp_path: Path, budget: int
) -> None:
    """Apply identical geometry to each chunk of frames and masks."""
    frames, masks = _make_half_split_frames(9)
    video = _write_mjpg_video(tmp_path / "data.avi", frames)
    mask = _write_mjpg_video(tmp_path / "mask.avi", masks)
    target = ImageSize(height=16, width=24)
    indices = (0, 2, 3, 5, 8)
    whole, labels = decode_clip(video, indices, mask_path=mask, cover=target)
    chunked, aligned = decode_clip(
        video, indices, mask_path=mask, cover=target, chunk_bytes=budget
    )
    assert_equal(chunked.shape, (5, 16, 24, 3))
    if aligned is None:
        msg = "Expected aligned to be present"
        raise AssertionError(msg)
    assert_equal(aligned.shape, (5, 16, 24))
    assert_array_equal(chunked, whole, strict=True)
    if labels is None:
        msg = "Expected labels to be present"
        raise AssertionError(msg)
    assert_array_equal(aligned, labels, strict=True)
    assert_(aligned[:, :, :12].all())
    assert_(not aligned[:, :, 12:].any())


def test_time_buckets_sample_real_frames_and_stack_for_vae(
    tmp_path: Path,
) -> None:
    """Batch compatible durations using actual frames from each clip."""
    long = _write_mjpg_video(
        tmp_path / "long.avi", _make_indexed_rgb_frames(10)
    )
    short = _write_mjpg_video(
        tmp_path / "short.avi", _make_indexed_rgb_frames(4)
    )
    size = ImageSize(height=32, width=48)
    samples = [VideoSample(path=p, start_frame=0) for p in (short, long, long)]
    dataset = VideoDataset(
        samples,
        [size],
        clip_length=(3, 5),
        target_fps=6.0,
        cache_dir=tmp_path / "cache",
    )
    sampler = BucketBatchSampler(dataset, batch_size=2, shuffle=False)
    loader = DataLoader(dataset, batch_sampler=sampler)
    for epoch in range(2):
        sampler.set_epoch(epoch)
        batches = {b["video"].shape[1]: b for b in loader}
        assert_equal(set(batches), {3, 5})
        assert_equal(batches[3]["frame_indices"].tolist(), [[0, 2, 3]])
        batch = batches[5]
        indices = [0, 2, 3, 5, 7]
        assert_equal(batch["frame_indices"].tolist(), [indices, indices])
        assert_equal(batch["fps"].tolist(), [6.0, 6.0])
        assert_equal(batch["source_fps"].tolist(), [10.0, 10.0])
        expected = read_clip(long, clip_length=10)[indices]
        torch.testing.assert_close(batch["video"][0], expected)
        inputs = prepare_vae_batch(
            batch["video"], temporal_factor=4, spatial_factor=16
        )
        assert_equal(inputs.shape, (2, 3, 5, 32, 48))
        torch.testing.assert_close(inputs[0], expected.transpose(0, 1) * 2 - 1)
    full_rate = VideoDataset(
        samples[1:],
        [size],
        clip_length=5,
        cache_dir=tmp_path / "cache",
    )
    torch.testing.assert_close(
        full_rate[0]["video"], read_clip(long, clip_length=5)
    )


@pytest.mark.parametrize("flip", [0.0, 1.0])
def test_byte_batches_reuse_cache_and_reduce_storage(
    tmp_path: Path, flip: float
) -> None:
    """Reuse cached frames and check the storage cost of compact output."""
    frames, masks = _make_half_split_frames(10)
    path = _write_mjpg_video(tmp_path / "sample.avi", frames)
    samples = [VideoSample(path=path, start_frame=i) for i in (0, 1)]
    sizes = [ImageSize(height=24, width=24)]
    cache = tmp_path / "cache"
    legacy = VideoDataset(
        samples,
        sizes,
        clip_length=5,
        cache_dir=cache,
        random_crop=True,
        flip_probability=flip,
    )
    compact = VideoDataset(
        samples,
        sizes,
        clip_length=5,
        cache_dir=cache,
        random_crop=True,
        flip_probability=flip,
        output_dtype=torch.uint8,
        include_mask=False,
    )
    expected = next(iter(DataLoader(legacy, batch_size=2)))
    batch = next(iter(DataLoader(compact, batch_size=2)))
    assert_equal(len(list(cache.glob("*.npz"))), 2)
    assert_("mask" not in batch)
    assert_(not batch["has_mask"].any())
    assert_equal(batch["video"].dtype, torch.uint8)
    assert_equal(
        batch["video"].untyped_storage().nbytes(), 2 * 5 * 3 * 24 * 24
    )
    torch.testing.assert_close(
        batch["frame_indices"], expected["frame_indices"], rtol=0, atol=0
    )
    torch.testing.assert_close(batch["video"].float() / 255, expected["video"])
    output = prepare_vae_batch(
        batch["video"],
        temporal_factor=4,
        spatial_factor=8,
        dtype=torch.float16,
    )
    reference = prepare_vae_batch(
        expected["video"], temporal_factor=4, spatial_factor=8
    )
    torch.testing.assert_close(output, reference.half())
    assert_equal(output.untyped_storage().nbytes(), 2 * batch["video"].nbytes)

    mask = _write_mjpg_video(tmp_path / "labels.avi", masks)
    labeled = [VideoSample(path=path, mask_path=mask)]
    with pytest.raises(ValueError, match="include_mask"):
        VideoDataset(labeled, sizes, clip_length=5, include_mask=False)
    item = VideoDataset(
        labeled,
        sizes,
        clip_length=5,
        output_dtype=torch.uint8,
        flip_probability=flip,
    )[0]
    assert_(item["has_mask"])
    torch.testing.assert_close(
        item["video"][:, :1] > 128, item["mask"], rtol=0, atol=0
    )


def test_decoder_threads_preserve_selected_frames_and_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve sampled frame values and aligned masks across thread counts."""
    frames, masks = _make_half_split_frames(10)
    path = _write_mjpg_video(tmp_path / "sample.avi", frames)
    mask = _write_mjpg_video(tmp_path / "labels.avi", masks)
    expected = read_clip(path, start_frame=1, clip_length=4, frame_stride=2)
    samples = [VideoSample(path=path, mask_path=mask, start_frame=1)]
    sizes = [ImageSize(height=32, width=48)]
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        actual = read_clip(
            path,
            start_frame=1,
            clip_length=4,
            frame_stride=2,
            output_dtype=torch.uint8,
            decoder_threads=2,
        )
        torch.testing.assert_close(actual.float() / 255, expected)
        item = VideoDataset(
            samples,
            sizes,
            clip_length=4,
            frame_stride=2,
            decoder_threads=2,
        )[0]
        torch.testing.assert_close(item["video"], expected)
        torch.testing.assert_close(
            item["video"][:, :1] > 0.5, item["mask"], rtol=0, atol=0
        )
    for threads in (0, -1, True):
        with pytest.raises(ValueError, match="decoder_threads"):
            VideoDataset(
                samples, sizes, clip_length=4, decoder_threads=threads
            )
    with pytest.raises(ValueError, match="output_dtype"):
        read_clip(path, clip_length=4, output_dtype=torch.float16)
    monkeypatch.delattr(cv2, "CAP_PROP_N_THREADS", raising=False)
    with pytest.raises(RuntimeError, match="CAP_PROP_N_THREADS"):
        read_clip(path, clip_length=4, decoder_threads=2)


@pytest.mark.parametrize("compact", [False, True])
def test_dataset_dataloader_workers(tmp_path: Path, *, compact: bool) -> None:
    """Collate clips consistently across persistent loader workers."""
    vid_a = _write_mjpg_video(
        tmp_path / "w_a.avi",
        _make_indexed_rgb_frames(6, height=24, width=32),
    )
    vid_b = _write_mjpg_video(
        tmp_path / "w_b.avi",
        _make_indexed_rgb_frames(6, height=24, width=32),
    )
    ds = VideoDataset(
        [
            VideoSample(path=vid_a, caption="a", start_frame=0),
            VideoSample(path=vid_b, caption="b", start_frame=1),
        ],
        [ImageSize(height=24, width=32)],
        clip_length=3,
        cache_dir=tmp_path / "worker_cache",
        mmap_cache=compact,
        output_dtype=torch.uint8 if compact else torch.float32,
        include_mask=not compact,
    )
    sampler = BucketBatchSampler(ds, batch_size=2, shuffle=False)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=2,
        persistent_workers=True,
    )
    batches = list(loader)
    assert_equal(len(batches), 1)
    batch = batches[0]
    assert_equal(batch["video"].shape, (2, 3, 3, 24, 32))
    if compact:
        assert_("mask" not in batch)
        assert_equal(batch["video"].dtype, torch.uint8)
    else:
        assert_equal(batch["mask"].shape, (2, 3, 1, 24, 32))
    assert_equal(batch["frame_indices"].shape, (2, 3))
    assert_equal(list(batch["caption"]), ["a", "b"])


def test_resize_crop_video_batch_and_gradients() -> None:
    """Keep video masks aligned and propagate gradients through the crop."""
    videos = torch.rand(2, 3, 3, 32, 48, requires_grad=True)
    masks = torch.zeros(2, 3, 1, 32, 48, dtype=torch.bool)
    masks[:, :, :, :, :24] = True
    target = ImageSize(height=16, width=16)

    cropped, cropped_masks = resize_crop_video_batch(
        videos,
        target,
        masks=masks,
    )
    assert_equal(cropped.shape, (2, 3, 3, 16, 16))
    assert_equal(cropped.dtype, videos.dtype)
    assert_(cropped.requires_grad)
    if cropped_masks is None:
        msg = "Expected cropped_masks to be present"
        raise AssertionError(msg)
    assert_equal(cropped_masks.shape, (2, 3, 1, 16, 16))
    assert_equal(cropped_masks.dtype, torch.bool)
    assert_(bool(cropped_masks[:, :, :, :, :8].all()))
    assert_(not bool(cropped_masks[:, :, :, :, 8:].any()))

    torch.autograd.backward(cropped.sum())
    if videos.grad is None:
        msg = "Expected videos.grad to be present"
        raise AssertionError(msg)

    bad_masks = torch.ones(2, 2, 1, 32, 48, dtype=torch.bool)
    with pytest.raises(TypeCheckError, match="masks"):
        resize_crop_video_batch(videos.detach(), target, masks=bad_masks)
