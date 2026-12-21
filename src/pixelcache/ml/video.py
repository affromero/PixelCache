"""Video clip decoding, aspect-ratio bucketed dataset, and batch resizing."""

import hashlib
import json
import math
import zipfile
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Protocol, TypedDict, runtime_checkable

import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int64, UInt8, jaxtyped
from klogr.path import path_exists, path_mkdir, path_open
from numpy.lib.npyio import NpzFile
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from torch.utils.data import Dataset
from typing_extensions import NotRequired

from pixelcache.ml.cache import (
    CacheCorruptionError,
    cache_path,
    load_mapped,
    save_archive,
)
from pixelcache.ml.decode import (
    VideoMetadata,
    decode_clip,
    probe_video_metadata,
    validate_decoder_threads,
)
from pixelcache.ml.diffusion import frame_offsets
from pixelcache.ml.geometry import (
    choose_bucket,
    compute_center_crop_offset,
    compute_cover_size,
    validate_positive_int_size,
)
from pixelcache.ml.io import (
    IMAGE_INTERPOLATION,
    MASK_INTERPOLATION,
    FileFingerprint,
    rgb_tensor,
    sha256_file,
    stat_file_fingerprint,
    validate_loader_output,
    verify_file_fingerprint,
)
from pixelcache.ml.transforms import resize_crop_batch
from pixelcache.tools.image import ImageSize

VIDEO_CACHE_FORMAT_VERSION = 1
_FPS_REL_TOL = 1e-3
_FPS_ABS_TOL = 1e-3


class VideoSample(BaseModel):
    """Immutable video sample descriptor for `VideoDataset`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    mask_path: Path | None = None
    caption: str = ""
    start_frame: StrictInt | None = Field(default=None, ge=0)


class VideoItem(TypedDict):
    """Dictionary returned by `VideoDataset.__getitem__`."""

    video: Float[torch.Tensor, "t 3 h w"] | UInt8[torch.Tensor, "t 3 h w"]
    mask: NotRequired[Bool[torch.Tensor, "t 1 h w"]]
    caption: str
    has_mask: bool
    frame_indices: Int64[torch.Tensor, "#frames"]
    source_fps: float
    fps: float


class VideoCacheKey(BaseModel):
    """Immutable content-addressed key for a preprocessed video clip entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = "video_clip"
    version: int = VIDEO_CACHE_FORMAT_VERSION
    video_digest: str
    mask_digest: str | None = None
    frame_indices: tuple[int, ...]
    target_height: int
    target_width: int
    cover_height: int
    cover_width: int
    interpolation: str = IMAGE_INTERPOLATION
    mask_interpolation: str = MASK_INTERPOLATION

    def digest(self) -> str:
        """Return a stable 64-character SHA-256 hex digest for this key."""
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class _IndexedVideoSample(BaseModel):
    """Internal immutable record built during `VideoDataset` indexing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    mask_path: Path | None
    caption: str
    start_frame: int | None
    frame_count: int
    source_size: ImageSize
    offsets: tuple[int, ...]
    source_fps: float
    fps: float
    bucket_index: int
    target_size: ImageSize
    cover_size: ImageSize
    video_fingerprint: FileFingerprint
    mask_fingerprint: FileFingerprint | None
    video_digest: str | None
    mask_digest: str | None


@jaxtyped(typechecker=beartype)
def _extract_video_archive(
    loaded: object,
    key: VideoCacheKey,
    target_path: Path,
) -> tuple[UInt8[np.ndarray, "t h w 3"], Bool[np.ndarray, "t h w"] | None]:
    """Validate and copy arrays from a loaded uncompressed `.npz` archive."""
    if not isinstance(loaded, NpzFile):
        msg = f"Video cache file is not an npz archive: {target_path}"
        raise CacheCorruptionError(msg)

    expected_has_mask = key.mask_digest is not None
    clip_len = len(key.frame_indices)
    expected_video_shape = (clip_len, key.cover_height, key.cover_width, 3)
    expected_mask_shape = (clip_len, key.cover_height, key.cover_width)
    expected_indices = np.asarray(key.frame_indices, dtype=np.int64)

    with loaded as archive:
        required = ("video", "has_mask", "frame_indices")
        if any(name not in archive.files for name in required):
            msg = f"Video cache archive missing required arrays: {target_path}"
            raise CacheCorruptionError(msg)

        has_mask_arr = archive["has_mask"]
        if has_mask_arr.dtype != np.bool_ or has_mask_arr.shape != ():
            msg = f"Invalid has_mask metadata in video cache: {target_path}"
            raise CacheCorruptionError(msg)
        if bool(has_mask_arr.item()) != expected_has_mask:
            msg = f"Video cache has_mask mismatch in {target_path}"
            raise CacheCorruptionError(msg)

        indices_arr = archive["frame_indices"]
        if (
            indices_arr.dtype != np.int64
            or indices_arr.shape != (clip_len,)
            or not np.array_equal(indices_arr, expected_indices)
        ):
            msg = f"Video cache frame_indices mismatch in {target_path}"
            raise CacheCorruptionError(msg)

        video_arr = archive["video"]
        if (
            video_arr.dtype != np.uint8
            or video_arr.shape != expected_video_shape
        ):
            msg = (
                f"Invalid video array in cache {target_path}: expected "
                f"uint8 {expected_video_shape}, got "
                f"{video_arr.dtype} {video_arr.shape}"
            )
            raise CacheCorruptionError(msg)
        video_out = np.ascontiguousarray(video_arr, dtype=np.uint8)

        mask_out: Bool[np.ndarray, "t h w"] | None = None
        if expected_has_mask:
            if "mask" not in archive.files:
                msg = f"Video cache missing mask array: {target_path}"
                raise CacheCorruptionError(msg)
            mask_arr = archive["mask"]
            if (
                mask_arr.dtype != np.bool_
                or mask_arr.shape != expected_mask_shape
            ):
                msg = (
                    f"Invalid mask array in cache {target_path}: expected "
                    f"bool {expected_mask_shape}, got "
                    f"{mask_arr.dtype} {mask_arr.shape}"
                )
                raise CacheCorruptionError(msg)
            mask_out = np.ascontiguousarray(mask_arr, dtype=np.bool_)
        elif "mask" in archive.files:
            msg = f"Unexpected mask array in video cache: {target_path}"
            raise CacheCorruptionError(msg)

    return video_out, mask_out


class _VideoClipCache:
    """Atomic cache of resized clips before augmentation."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        version: int = VIDEO_CACHE_FORMAT_VERSION,
        mmap_cache: bool = False,
    ) -> None:
        """Initialize the video cache directory."""
        self._cache_dir = Path(cache_dir)
        self._version = version
        self._mapped = mmap_cache
        path_mkdir(self._cache_dir, parents=True, exist_ok=True)

    @property
    def version(self) -> int:
        """Return the active video cache format version."""
        return self._version

    def entry_path(self, key: VideoCacheKey) -> Path:
        """Return the cache path for `key`."""
        return cache_path(self._cache_dir, key.digest(), mapped=self._mapped)

    @jaxtyped(typechecker=beartype)
    def load(
        self,
        key: VideoCacheKey,
    ) -> (
        tuple[UInt8[np.ndarray, "t h w 3"], Bool[np.ndarray, "t h w"] | None]
        | None
    ):
        """Load and validate a cached clip entry, or return `None` on miss."""
        target_path = self.entry_path(key)
        target_str = str(target_path)
        if not path_exists(target_str):
            return None
        if self._mapped:
            return load_mapped(
                target_path,
                (len(key.frame_indices), key.cover_height, key.cover_width),
                has_mask=key.mask_digest is not None,
            )
        try:
            with path_open(target_str, "rb") as handle:
                loaded = np.load(handle, allow_pickle=False)
                return _extract_video_archive(loaded, key, target_path)
        except CacheCorruptionError:
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
            KeyError,
        ) as exc:
            msg = f"Failed to load video cache archive {target_path}: {exc}"
            raise CacheCorruptionError(msg) from exc

    @jaxtyped(typechecker=beartype)
    def save(
        self,
        key: VideoCacheKey,
        video: UInt8[np.ndarray, "t h w 3"],
        mask: Bool[np.ndarray, "t h w"] | None,
    ) -> Path:
        """Atomically persist a resized clip and optional mask."""
        return save_archive(
            self.entry_path(key), video, mask, key.frame_indices
        )


class _FrameBatch(Protocol):
    @property
    def data(self) -> UInt8[torch.Tensor, "t 3 h w"]: ...


@runtime_checkable
class _ClipDecoder(Protocol):
    """The batch interface of a caller-owned TorchCodec VideoDecoder."""

    def __len__(self) -> int: ...

    def get_frames_at(self, indices: list[int]) -> _FrameBatch: ...

    @property
    def cpu_fallback(self) -> object: ...


@jaxtyped(typechecker=beartype)
def read_clip(
    path: str | Path | _ClipDecoder,
    *,
    start_frame: int = 0,
    clip_length: int,
    frame_stride: int = 1,
    output_dtype: torch.dtype = torch.float32,
    decoder_threads: int = 1,
) -> Float[torch.Tensor, "t 3 h w"] | UInt8[torch.Tensor, "t 3 h w"]:
    """Decode TCHW RGB as float32 in [0, 1] or uint8 in [0, 255].

    Paths use OpenCV on CPU. An open TorchCodec decoder supplies a batch
    on its own device. Configure it for NCHW uint8 with exact seeking.
    """
    validate_loader_output(output_dtype)
    if type(start_frame) is not int or start_frame < 0:
        msg = "start_frame must be a non-negative integer"
        raise ValueError(msg)
    offsets = frame_offsets(
        clip_length, source_fps=1.0, frame_stride=frame_stride
    )
    indices = tuple(start_frame + i for i in offsets)
    if isinstance(path, str | Path):
        frames, _ = decode_clip(
            Path(path),
            indices,
            decoder_threads=decoder_threads,
        )
        return rgb_tensor(frames, output_dtype)
    if type(decoder_threads) is not int or decoder_threads != 1:
        msg = "Configure decoder_threads on the supplied decoder instead"
        raise ValueError(msg)
    if indices[-1] >= len(path):
        msg = f"Requested frame {indices[-1]} exceeds frame count {len(path)}"
        raise ValueError(msg)
    batch = path.get_frames_at(indices=list(indices))
    if path.cpu_fallback:
        msg = f"Video decoder reported CPU fallback: {path.cpu_fallback}"
        raise RuntimeError(msg)
    pixels = batch.data
    if (
        pixels.ndim != 4
        or pixels.shape[:2] != (clip_length, 3)
        or pixels.numel() == 0
        or pixels.dtype != torch.uint8
    ):
        msg = f"Expected {clip_length} uint8 TCHW RGB frames, got {pixels.shape} {pixels.dtype}"
        raise ValueError(msg)
    return rgb_tensor(pixels, output_dtype)


@jaxtyped(typechecker=beartype)
def resize_crop_video_batch(
    videos: Float[torch.Tensor, "b t c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b t 1 h w"] | None = None,
) -> tuple[
    Float[torch.Tensor, "b t c h1 w1"],
    Bool[torch.Tensor, "b t 1 h1 w1"] | None,
]:
    """Cover-resize and center-crop a BTCHW video batch and optional masks."""
    if videos.numel() == 0:
        msg = f"videos must be non-empty, got shape {tuple(videos.shape)}"
        raise ValueError(msg)
    batch_size, time_steps, channels, height, width = videos.shape
    flat_videos = videos.reshape(
        batch_size * time_steps,
        channels,
        height,
        width,
    )
    flat_masks: Bool[torch.Tensor, "bt 1 h w"] | None = None
    if masks is not None:
        if masks.device != videos.device:
            msg = (
                "masks and videos must reside on the same device: "
                f"got {masks.device} and {videos.device}"
            )
            raise ValueError(msg)
        if (
            masks.shape[0] != batch_size
            or masks.shape[1] != time_steps
            or masks.shape[-2:] != (height, width)
        ):
            msg = (
                "masks must align with videos in batch, time, and spatial "
                f"dimensions: got {tuple(masks.shape)} vs {tuple(videos.shape)}"
            )
            raise ValueError(msg)
        flat_masks = masks.reshape(batch_size * time_steps, 1, height, width)

    cropped_flat, cropped_masks_flat = resize_crop_batch(
        flat_videos,
        size,
        masks=flat_masks,
    )
    out_h, out_w = cropped_flat.shape[-2], cropped_flat.shape[-1]
    cropped_videos = cropped_flat.reshape(
        batch_size,
        time_steps,
        channels,
        out_h,
        out_w,
    )
    cropped_masks = (
        None
        if cropped_masks_flat is None
        else cropped_masks_flat.reshape(
            batch_size, time_steps, 1, out_h, out_w
        )
    )
    return cropped_videos, cropped_masks


def _derive_item_rng(seed: int, epoch: int, index: int) -> np.random.Generator:
    """Create a reproducible NumPy RNG for `(seed, epoch, index)`."""
    digest = hashlib.sha256(f"{seed}:{epoch}:{index}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class VideoDataset(Dataset[VideoItem]):
    """Aspect-ratio bucketed dataset yielding fixed-length CPU video clips."""

    def __init__(
        self,
        samples: Sequence[VideoSample],
        buckets: Sequence[ImageSize],
        *,
        clip_length: int | Sequence[int],
        frame_stride: int = 1,
        target_fps: float | None = None,
        random_start: bool = False,
        cache_dir: str | Path | None = None,
        mmap_cache: bool = False,
        deduplicate: bool = False,
        seed: int = 0,
        random_crop: bool = False,
        flip_probability: float = 0.0,
        output_dtype: torch.dtype = torch.float32,
        include_mask: bool = True,
        decoder_threads: int = 1,
    ) -> None:
        """Index samples and assign buckets.

        Set output_dtype to torch.uint8 to delay scaling until VAE preparation.
        Set include_mask=False for unmasked samples to omit the mask key.
        decoder_threads limits FFmpeg threads per stream in each worker.
        mmap_cache uses private memory mappings for fixed windows in cache_dir.
        """
        validate_loader_output(
            output_dtype,
            include_mask=include_mask,
            mask_paths=(sample.mask_path for sample in samples),
        )
        validate_decoder_threads(decoder_threads)
        self._output_dtype = output_dtype
        self._include_mask = include_mask
        self._decoder_threads = decoder_threads
        lengths = (
            (clip_length,)
            if isinstance(clip_length, int)
            else tuple(clip_length)
        )
        if not lengths or any(type(n) is not int or n < 1 for n in lengths):
            msg = "clip_length must specify one or more positive integers"
            raise ValueError(msg)
        lengths = tuple(sorted(set(lengths), reverse=True))
        if not samples:
            msg = "samples must be non-empty"
            raise ValueError(msg)
        if not buckets:
            msg = "buckets must be non-empty"
            raise ValueError(msg)
        if isinstance(seed, bool) or not isinstance(seed, int):
            msg = f"seed must be an integer, got {seed}"
            raise TypeError(msg)
        if (
            not math.isfinite(flip_probability)
            or flip_probability < 0.0
            or flip_probability > 1.0
        ):
            msg = (
                "flip_probability must be in [0.0, 1.0], "
                f"got {flip_probability}"
            )
            raise ValueError(msg)
        if mmap_cache and cache_dir is None:
            msg = "mmap_cache requires cache_dir"
            raise ValueError(msg)
        if random_start and cache_dir is not None:
            msg = (
                "random_start=True cannot be combined with disk caching "
                "(cache_dir must be None)"
            )
            raise ValueError(msg)

        self._buckets = tuple(validate_positive_int_size(b) for b in buckets)
        self._lengths = lengths
        self._frame_stride = frame_stride
        self._random_start = random_start
        self._seed = seed
        self._random_crop = random_crop
        self._flip_probability = float(flip_probability)
        self._cache = (
            _VideoClipCache(cache_dir, mmap_cache=mmap_cache)
            if cache_dir is not None
            else None
        )

        need_digest = deduplicate or cache_dir is not None
        seen: set[tuple[str, str | None, str, int | None]] = set()
        records: list[_IndexedVideoSample] = []

        # Multiple captions and clip windows can share a large source file.
        @cache
        def inspect_source(
            path: Path,
        ) -> tuple[FileFingerprint, VideoMetadata, str | None]:
            return (
                stat_file_fingerprint(path),
                probe_video_metadata(path),
                sha256_file(path) if need_digest else None,
            )

        for sample in samples:
            video_fp, meta, video_digest = inspect_source(sample.path)
            available = meta.frame_count - (sample.start_frame or 0)
            for length in lengths:
                offsets = frame_offsets(
                    length,
                    source_fps=meta.fps,
                    target_fps=target_fps,
                    frame_stride=frame_stride,
                )
                if offsets[-1] < available:
                    break
            else:
                msg = (
                    f"Video {sample.path} has {available} available frames, "
                    f"fewer than required span {offsets[-1] + 1}"
                )
                raise ValueError(msg)

            mask_fp: FileFingerprint | None = None
            mask_digest: str | None = None
            if sample.mask_path is not None:
                mask_fp, mask_meta, mask_digest = inspect_source(
                    sample.mask_path
                )
                if mask_meta.size != meta.size:
                    msg = (
                        f"Mask video {sample.mask_path} size {mask_meta.size} "
                        f"does not match video size {meta.size}"
                    )
                    raise ValueError(msg)
                if mask_meta.frame_count != meta.frame_count:
                    msg = (
                        f"Mask video {sample.mask_path} frame count "
                        f"{mask_meta.frame_count} does not match video "
                        f"frame count {meta.frame_count}"
                    )
                    raise ValueError(msg)
                if not math.isclose(
                    mask_meta.fps,
                    meta.fps,
                    rel_tol=_FPS_REL_TOL,
                    abs_tol=_FPS_ABS_TOL,
                ):
                    msg = (
                        f"Mask video {sample.mask_path} FPS {mask_meta.fps} "
                        f"does not match video FPS {meta.fps}"
                    )
                    raise ValueError(msg)

            if deduplicate and video_digest is not None:
                dedup_key = (
                    video_digest,
                    mask_digest,
                    sample.caption,
                    sample.start_frame,
                )
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

            bucket_idx = choose_bucket(meta.size, self._buckets)
            target_size = self._buckets[bucket_idx]
            cover_size = compute_cover_size(meta.size, target_size)
            records.append(
                _IndexedVideoSample(
                    path=sample.path,
                    mask_path=sample.mask_path,
                    caption=sample.caption,
                    start_frame=sample.start_frame,
                    frame_count=meta.frame_count,
                    bucket_index=bucket_idx
                    + lengths.index(length) * len(self._buckets),
                    source_size=meta.size,
                    offsets=offsets,
                    source_fps=meta.fps,
                    fps=target_fps
                    if target_fps is not None
                    else meta.fps / frame_stride,
                    target_size=target_size,
                    cover_size=cover_size,
                    video_fingerprint=video_fp,
                    mask_fingerprint=mask_fp,
                    video_digest=video_digest,
                    mask_digest=mask_digest,
                )
            )

        self._records = tuple(records)
        self._bucket_indices = tuple(rec.bucket_index for rec in self._records)

    @property
    def bucket_indices(self) -> tuple[int, ...]:
        """Return index-aligned bucket indices for sampler compatibility."""
        return self._bucket_indices

    @property
    def buckets(self) -> tuple[ImageSize, ...]:
        """Return the validated target bucket dimensions."""
        return self._buckets

    @property
    def clip_lengths(self) -> tuple[int, ...]:
        """Return temporal bucket lengths, longest first."""
        return self._lengths

    @property
    def frame_stride(self) -> int:
        """Return the frame sampling stride."""
        return self._frame_stride

    def __len__(self) -> int:
        """Return the number of indexed video samples."""
        return len(self._records)

    def _parse_key(self, index: int | tuple[int, int]) -> tuple[int, int]:
        """Parse an integer or `(epoch, index)` key into `(epoch, idx)`."""
        if isinstance(index, tuple):
            epoch, raw_idx = index
            if (
                isinstance(epoch, bool)
                or not isinstance(epoch, int)
                or epoch < 0
            ):
                msg = f"epoch must be a non-negative integer, got {epoch}"
                raise ValueError(msg)
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                msg = f"index must be an integer, got {raw_idx}"
                raise TypeError(msg)
        elif isinstance(index, int) and not isinstance(index, bool):
            epoch, raw_idx = 0, index
        else:
            msg = f"Unsupported dataset key: {index!r}"
            raise TypeError(msg)

        size = len(self._records)
        resolved = raw_idx + size if raw_idx < 0 else raw_idx
        if resolved < 0 or resolved >= size:
            msg = f"Dataset index {raw_idx} out of range for size {size}"
            raise IndexError(msg)
        return epoch, resolved

    @jaxtyped(typechecker=beartype)
    def _load_cover_clip(
        self,
        record: _IndexedVideoSample,
        frame_indices: tuple[int, ...],
    ) -> tuple[UInt8[np.ndarray, "t h w 3"], Bool[np.ndarray, "t h w"] | None]:
        """Load a cover-resized clip from cache or decode and resize it."""
        cache_key: VideoCacheKey | None = None
        if self._cache is not None and record.video_digest is not None:
            cache_key = VideoCacheKey(
                version=self._cache.version,
                video_digest=record.video_digest,
                mask_digest=record.mask_digest,
                frame_indices=frame_indices,
                target_height=record.target_size.height,
                target_width=record.target_size.width,
                cover_height=record.cover_size.height,
                cover_width=record.cover_size.width,
            )
            cached = self._cache.load(cache_key)
            if cached is not None:
                return cached

        cover_frames, cover_mask = decode_clip(
            record.path,
            frame_indices,
            mask_path=record.mask_path,
            source_size=record.source_size,
            cover=record.cover_size,
            decoder_threads=self._decoder_threads,
        )
        if self._cache is not None and cache_key is not None:
            self._cache.save(cache_key, cover_frames, cover_mask)
        return cover_frames, cover_mask

    def __getitem__(self, index: int | tuple[int, int]) -> VideoItem:
        """Load, crop, flip, and return one clip item on CPU."""
        epoch, item_idx = self._parse_key(index)
        record = self._records[item_idx]
        verify_file_fingerprint(record.path, record.video_fingerprint)
        if (
            record.mask_path is not None
            and record.mask_fingerprint is not None
        ):
            verify_file_fingerprint(record.mask_path, record.mask_fingerprint)

        rng = _derive_item_rng(self._seed, epoch, item_idx)
        max_start = record.frame_count - 1 - record.offsets[-1]
        if record.start_frame is not None:
            start_frame = record.start_frame
        elif self._random_start:
            start_frame = int(rng.integers(0, max_start + 1))
        else:
            start_frame = max_start // 2

        frame_indices = tuple(start_frame + i for i in record.offsets)
        cover_frames, cover_mask = self._load_cover_clip(record, frame_indices)

        target_h = record.target_size.height
        target_w = record.target_size.width
        if self._random_crop:
            top = int(rng.integers(0, record.cover_size.height - target_h + 1))
            left = int(rng.integers(0, record.cover_size.width - target_w + 1))
        else:
            top, left = compute_center_crop_offset(
                record.cover_size,
                record.target_size,
            )

        cropped_frames = cover_frames[
            :,
            top : top + target_h,
            left : left + target_w,
            :,
        ]
        cropped_mask = (
            None
            if cover_mask is None
            else cover_mask[:, top : top + target_h, left : left + target_w]
        )

        if (
            self._flip_probability > 0.0
            and float(rng.random()) < self._flip_probability
        ):
            cropped_frames = cropped_frames[:, :, ::-1, :]
            if cropped_mask is not None:
                cropped_mask = cropped_mask[:, :, ::-1]

        item = VideoItem(
            video=rgb_tensor(cropped_frames, self._output_dtype),
            caption=record.caption,
            has_mask=cropped_mask is not None,
            frame_indices=torch.tensor(frame_indices, dtype=torch.int64),
            source_fps=record.source_fps,
            fps=record.fps,
        )
        if cropped_mask is not None:
            item["mask"] = torch.from_numpy(
                np.array(cropped_mask, dtype=np.bool_, copy=True)
            ).unsqueeze(1)
        elif self._include_mask:
            item["mask"] = torch.ones(
                (len(frame_indices), 1, target_h, target_w),
                dtype=torch.bool,
            )
        return item
