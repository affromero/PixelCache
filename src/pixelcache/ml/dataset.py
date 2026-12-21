"""Aspect-ratio bucketed dataset and deterministic batch sampler."""

import hashlib
import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, UInt8, jaxtyped
from pydantic import BaseModel, ConfigDict
from torch.utils.data import Dataset, Sampler
from typing_extensions import NotRequired

from pixelcache.ml.cache import CacheKey, PreprocessedCache
from pixelcache.ml.geometry import (
    choose_bucket,
    compute_center_crop_offset,
    compute_cover_size,
    validate_positive_int_size,
)
from pixelcache.ml.io import (
    FileFingerprint,
    decode_mask_bool,
    decode_rgb_uint8,
    read_image_header_size,
    resize_cover_arrays,
    rgb_tensor,
    sha256_file,
    stat_file_fingerprint,
    validate_loader_output,
    verify_file_fingerprint,
)
from pixelcache.tools.image import ImageSize


class ImageSample(BaseModel):
    """Immutable metadata describing a single training or inference sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path | str
    caption: str
    mask_path: Path | str | None = None


class DatasetItem(TypedDict):
    """Collated-friendly CPU sample returned by `ImageDataset.__getitem__`."""

    image: Float[torch.Tensor, "3 h w"] | UInt8[torch.Tensor, "3 h w"]
    mask: NotRequired[Bool[torch.Tensor, "1 h w"]]
    caption: str
    has_mask: bool


class _IndexedSample(BaseModel):
    """Internal immutable index entry captured during dataset construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample: ImageSample
    image_path: Path
    mask_path: Path | None
    image_fingerprint: FileFingerprint
    mask_fingerprint: FileFingerprint | None
    image_digest: str | None
    mask_digest: str | None
    source_height: int
    source_width: int
    bucket_index: int
    cover_height: int
    cover_width: int


def _make_rng(*parts: str | int) -> np.random.Generator:
    """Create an independent deterministic NumPy RNG from stable inputs.

    Args:
        *parts: Ordered string or integer components hashed with SHA-256.

    Returns:
        Isolated `numpy.random.Generator` backed by `PCG64`.

    """
    payload = json.dumps(list(parts), separators=(",", ":")).encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed_int))


def _validate_non_negative_int(value: int, *, name: str) -> int:
    """Validate that `value` is a non-negative integer and not a boolean.

    Args:
        value: Integer value to validate.
        name: Parameter name used in error messages.

    Returns:
        Validated integer value.

    Raises:
        ValueError: If `value` is a boolean or negative.

    """
    if isinstance(value, bool) or value < 0:
        msg = f"{name} must be a non-negative integer, got {value}"
        raise ValueError(msg)
    return value


class ImageDataset(Dataset[DatasetItem]):
    """Aspect-ratio bucketed image dataset with optional caching and dedup.

    Indexes EXIF-aware header dimensions without decoding pixels, rejects
    mismatched masks up front, and checks source file fingerprints before each
    load. Supports both ordinary integer indexing (`dataset[idx]`, using epoch
    `0`) and `(epoch, idx)` tuple indexing for persistent `DataLoader` workers.
    """

    def __init__(
        self,
        samples: Sequence[ImageSample],
        buckets: Sequence[ImageSize],
        *,
        cache_dir: str | Path | None = None,
        mmap_cache: bool = False,
        deduplicate: bool = False,
        seed: int = 0,
        random_crop: bool = False,
        flip_probability: float = 0.0,
        output_dtype: torch.dtype = torch.float32,
        include_mask: bool = True,
    ) -> None:
        """Index samples into aspect-ratio buckets.

        Args:
            samples: Sequence of `ImageSample` entries.
            buckets: Non-empty sequence of positive integer `ImageSize`
                buckets.
            cache_dir: Optional directory for persistent cover caches.
            mmap_cache: Memory-map cached pixels. Requires `cache_dir`.
            deduplicate: If `True`, drop exact duplicates matching
                `(image_digest, mask_digest, caption)` while keeping first
                occurrences.
            seed: Base deterministic seed for per-sample crop and flip RNG.
            random_crop: If `True`, draw a deterministic per-epoch random crop
                within the resized cover image; otherwise center crop.
            flip_probability: Probability in `[0.0, 1.0]` of horizontal flip
                applied jointly to image and mask.
            output_dtype: CPU RGB as float32 in [0, 1] or uint8 in [0, 255].
            include_mask: Set to False to omit the mask key for unmasked data.

        Raises:
            ValueError: If `buckets` is empty or invalid, `seed` or
                `flip_probability` is invalid, or any mask header dimensions do
                not match its image.

        """
        validate_loader_output(
            output_dtype,
            include_mask=include_mask,
            mask_paths=(sample.mask_path for sample in samples),
        )
        self._output_dtype = output_dtype
        self._include_mask = include_mask
        if not buckets:
            msg = "buckets must be non-empty"
            raise ValueError(msg)
        if isinstance(seed, bool):
            msg = f"seed must be an integer, got {seed!r}"
            raise TypeError(msg)
        if (
            not math.isfinite(flip_probability)
            or flip_probability < 0.0
            or flip_probability > 1.0
        ):
            msg = (
                "flip_probability must be between 0.0 and 1.0, "
                f"got {flip_probability}"
            )
            raise ValueError(msg)

        self._buckets = tuple(
            validate_positive_int_size(bucket) for bucket in buckets
        )
        if mmap_cache and cache_dir is None:
            msg = "mmap_cache requires cache_dir"
            raise ValueError(msg)
        self._cache = (
            PreprocessedCache(cache_dir, mmap_cache=mmap_cache)
            if cache_dir is not None
            else None
        )
        self._seed = seed
        self._random_crop = random_crop
        self._flip_probability = float(flip_probability)

        need_digests = deduplicate or self._cache is not None
        seen_dedup_keys: set[tuple[str, str | None, str]] = set()
        records: list[_IndexedSample] = []

        for sample in samples:
            image_path = Path(sample.path)
            mask_path = (
                Path(sample.mask_path)
                if sample.mask_path is not None
                else None
            )
            image_fp = stat_file_fingerprint(image_path)
            source_size = read_image_header_size(image_path)

            mask_fp: FileFingerprint | None = None
            if mask_path is not None:
                mask_fp = stat_file_fingerprint(mask_path)
                mask_size = read_image_header_size(mask_path)
                if mask_size != source_size:
                    msg = (
                        f"Mask dimensions {mask_size} do not match image "
                        f"dimensions {source_size} for {image_path} and "
                        f"{mask_path}"
                    )
                    raise ValueError(msg)

            image_digest: str | None = None
            mask_digest: str | None = None
            if need_digests:
                image_digest = sha256_file(image_path)
                if mask_path is not None:
                    mask_digest = sha256_file(mask_path)

            if deduplicate and image_digest is not None:
                dedup_key = (image_digest, mask_digest, sample.caption)
                if dedup_key in seen_dedup_keys:
                    continue
                seen_dedup_keys.add(dedup_key)

            bucket_index = choose_bucket(source_size, self._buckets)
            target_bucket = self._buckets[bucket_index]
            cover = compute_cover_size(source_size, target_bucket)
            records.append(
                _IndexedSample(
                    sample=sample,
                    image_path=image_path,
                    mask_path=mask_path,
                    image_fingerprint=image_fp,
                    mask_fingerprint=mask_fp,
                    image_digest=image_digest,
                    mask_digest=mask_digest,
                    source_height=source_size.height,
                    source_width=source_size.width,
                    bucket_index=bucket_index,
                    cover_height=cover.height,
                    cover_width=cover.width,
                )
            )

        self._records = tuple(records)

    @property
    def buckets(self) -> tuple[ImageSize, ...]:
        """Return the validated target buckets."""
        return self._buckets

    @property
    def bucket_indices(self) -> tuple[int, ...]:
        """Return the assigned bucket index for each kept sample."""
        return tuple(record.bucket_index for record in self._records)

    @property
    def samples(self) -> tuple[ImageSample, ...]:
        """Return the kept `ImageSample` entries after optional dedup."""
        return tuple(record.sample for record in self._records)

    @property
    def cache(self) -> PreprocessedCache | None:
        """Return the configured persistent cache, or `None` if disabled."""
        return self._cache

    def __len__(self) -> int:
        """Return the number of indexed samples.

        Returns:
            Count of kept samples in the dataset.

        """
        return len(self._records)

    @jaxtyped(typechecker=beartype)
    def _load_cover_arrays(
        self,
        record: _IndexedSample,
        target: ImageSize,
    ) -> tuple[UInt8[np.ndarray, "h w 3"], Bool[np.ndarray, "h w"] | None]:
        """Load or compute deterministic cover-resized RGB and optional mask.

        Args:
            record: Indexed sample metadata.
            target: Target bucket `ImageSize`.

        Returns:
            Tuple `(cover_image_u8, cover_mask_bool_or_none)`.

        """
        cover = ImageSize(
            height=record.cover_height,
            width=record.cover_width,
        )
        if self._cache is not None and record.image_digest is not None:
            key = CacheKey(
                version=self._cache.version,
                image_digest=record.image_digest,
                mask_digest=record.mask_digest,
                target_height=target.height,
                target_width=target.width,
                cover_height=cover.height,
                cover_width=cover.width,
            )
            cached = self._cache.load(key)
            if cached is not None:
                return cached
            image_u8 = decode_rgb_uint8(record.image_path)
            mask_bool = (
                decode_mask_bool(record.mask_path)
                if record.mask_path is not None
                else None
            )
            resized_image, resized_mask = resize_cover_arrays(
                image_u8,
                cover,
                mask=mask_bool,
            )
            self._cache.save(key, resized_image, mask=resized_mask)
            return resized_image, resized_mask

        image_u8 = decode_rgb_uint8(record.image_path)
        mask_bool = (
            decode_mask_bool(record.mask_path)
            if record.mask_path is not None
            else None
        )
        return resize_cover_arrays(image_u8, cover, mask=mask_bool)

    def __getitem__(self, index: int | tuple[int, int]) -> DatasetItem:
        """Load, preprocess, crop, and optionally flip one sample.

        Args:
            index: Either a sample integer index (uses `epoch=0`) or an
                `(epoch, sample_index)` tuple.

        Returns:
            CPU CHW RGB image, caption, has_mask and, when enabled, a
            boolean 1HW mask.

        Raises:
            TypeError: If `index` is neither an `int` nor a `(int, int)` tuple.
            IndexError: If the sample index is out of bounds.

        """
        if isinstance(index, tuple):
            if (
                len(index) != 2
                or not isinstance(index[0], int)
                or not isinstance(index[1], int)
                or isinstance(index[1], bool)
            ):
                msg = f"Tuple index must be (epoch, index) ints, got {index!r}"
                raise TypeError(msg)
            epoch = _validate_non_negative_int(index[0], name="epoch")
            sample_idx = index[1]
        elif isinstance(index, int) and not isinstance(index, bool):
            epoch = 0
            sample_idx = index
        else:
            msg = f"Index must be int or (epoch, index) tuple, got {index!r}"
            raise TypeError(msg)

        count = len(self._records)
        if sample_idx < 0:
            sample_idx += count
        if sample_idx < 0 or sample_idx >= count:
            msg = f"Sample index {index!r} out of range for length {count}"
            raise IndexError(msg)

        record = self._records[sample_idx]
        verify_file_fingerprint(record.image_path, record.image_fingerprint)
        if (
            record.mask_path is not None
            and record.mask_fingerprint is not None
        ):
            verify_file_fingerprint(record.mask_path, record.mask_fingerprint)

        target = self._buckets[record.bucket_index]
        cover = ImageSize(
            height=record.cover_height,
            width=record.cover_width,
        )
        cover_image, cover_mask = self._load_cover_arrays(record, target)

        rng: np.random.Generator | None = None
        if self._random_crop or self._flip_probability > 0.0:
            rng = _make_rng(
                "pixelcache.ml.sample",
                self._seed,
                epoch,
                sample_idx,
                str(record.image_path),
                "" if record.mask_path is None else str(record.mask_path),
                target.height,
                target.width,
            )

        if self._random_crop and rng is not None:
            max_top = cover.height - target.height
            max_left = cover.width - target.width
            top = int(rng.integers(0, max_top + 1)) if max_top > 0 else 0
            left = int(rng.integers(0, max_left + 1)) if max_left > 0 else 0
        else:
            top, left = compute_center_crop_offset(cover, target)

        bottom = top + target.height
        right = left + target.width
        cropped_image = cover_image[top:bottom, left:right, :]
        cropped_mask = (
            None if cover_mask is None else cover_mask[top:bottom, left:right]
        )

        if (
            self._flip_probability > 0.0
            and rng is not None
            and float(rng.random()) < self._flip_probability
        ):
            cropped_image = cropped_image[:, ::-1, :]
            if cropped_mask is not None:
                cropped_mask = cropped_mask[:, ::-1]

        item = DatasetItem(
            image=rgb_tensor(cropped_image, self._output_dtype),
            caption=record.sample.caption,
            has_mask=cropped_mask is not None,
        )
        if cropped_mask is not None:
            item["mask"] = torch.from_numpy(cropped_mask.copy()).unsqueeze(0)
        elif self._include_mask:
            item["mask"] = torch.ones(
                (1, target.height, target.width),
                dtype=torch.bool,
            )
        return item


class _BucketDataset(Protocol):
    @property
    def bucket_indices(self) -> Sequence[int]:
        """Return a bucket assignment for every dataset item."""
        ...


class BucketBatchSampler(Sampler[list[tuple[int, int]]]):
    """Batch sampler grouping samples by aspect-ratio bucket.

    Yields batches of `(epoch, index)` tuples so persistent `DataLoader`
    workers receive epoch updates directly from the sampler.
    """

    def __init__(
        self,
        dataset: _BucketDataset,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Initialize the bucketed batch sampler.

        Args:
            dataset: Image or video dataset with bucket assignments.
            rank: Zero-based rank for manual distributed sharding.
            world_size: Number of ranks. Pad with repeated batches to keep
                step counts equal, or truncate with `drop_last=True`.
            batch_size: Positive number of samples per batch.
            shuffle: Whether to deterministically shuffle samples within each
                bucket and batch order across buckets each epoch.
            drop_last: If `True`, drop the incomplete trailing batch in each
                bucket independently.
            seed: Base deterministic seed combined with `epoch`.

        Raises:
            ValueError: If `batch_size < 1` or `seed` is a boolean.

        """
        super().__init__()
        if isinstance(batch_size, bool) or batch_size < 1:
            msg = f"batch_size must be a positive integer, got {batch_size}"
            raise ValueError(msg)
        if isinstance(seed, bool):
            msg = f"seed must be an integer, got {seed!r}"
            raise TypeError(msg)

        if (
            type(rank) is not int
            or type(world_size) is not int
            or world_size < 1
            or not 0 <= rank < world_size
        ):
            msg = "rank must be an integer in [0, world_size)"
            raise ValueError(msg)
        self._rank = rank
        self._world_size = world_size
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._drop_last = drop_last
        self._seed = seed
        self._epoch = 0

        grouped: dict[int, list[int]] = {}
        for sample_idx, bucket_idx in enumerate(dataset.bucket_indices):
            grouped.setdefault(bucket_idx, []).append(sample_idx)
        self._bucket_groups: tuple[tuple[int, ...], ...] = tuple(
            tuple(grouped[bucket_idx]) for bucket_idx in sorted(grouped)
        )

    @property
    def epoch(self) -> int:
        """Return the active epoch used for shuffling and `(epoch, index)`."""
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic shuffling and worker augmentation.

        Args:
            epoch: Non-negative integer epoch number.

        """
        self._epoch = _validate_non_negative_int(epoch, name="epoch")

    def __len__(self) -> int:
        """Return total number of batches yielded per epoch.

        Returns:
            Number of batches on this rank.

        """
        total = 0
        for group in self._bucket_groups:
            count = len(group)
            if self._drop_last:
                total += count // self._batch_size
            else:
                total += (count + self._batch_size - 1) // self._batch_size
        if self._drop_last:
            return total // self._world_size
        return (total + self._world_size - 1) // self._world_size

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        """Yield batches of `(epoch, index)` tuples from homogeneous buckets.

        Yields:
            Lists of `(epoch, sample_index)` tuples belonging to one bucket.

        """
        rng = (
            _make_rng("pixelcache.ml.sampler", self._seed, self._epoch)
            if self._shuffle
            else None
        )
        batches: list[list[tuple[int, int]]] = []
        for group in self._bucket_groups:
            indices = list(group)
            if rng is not None and len(indices) > 1:
                order = rng.permutation(len(indices))
                indices = [indices[int(pos)] for pos in order]
            for start in range(0, len(indices), self._batch_size):
                chunk = indices[start : start + self._batch_size]
                if self._drop_last and len(chunk) < self._batch_size:
                    continue
                batches.append([(self._epoch, idx) for idx in chunk])

        if rng is not None and len(batches) > 1:
            batch_order = rng.permutation(len(batches))
            batches = [batches[int(pos)] for pos in batch_order]

        # All ranks share the same permutation. Pad only at the batch
        # boundary so different spatial or temporal buckets never mix.
        for step in range(len(self)):
            position = step * self._world_size + self._rank
            yield batches[position % len(batches)]
