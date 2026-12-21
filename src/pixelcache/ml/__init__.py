"""ML preprocessing transforms, aspect-ratio bucketed dataset, and cache."""

from pixelcache.ml.cache import (
    CACHE_FORMAT_VERSION,
    CacheCorruptionError,
    CacheKey,
    PreprocessedCache,
)
from pixelcache.ml.dataset import (
    BucketBatchSampler,
    DatasetItem,
    ImageDataset,
    ImageSample,
)
from pixelcache.ml.diffusion import frame_offsets, prepare_vae_batch
from pixelcache.ml.geometry import choose_bucket
from pixelcache.ml.io import SourceFileChangedError
from pixelcache.ml.transforms import (
    normalize_batch,
    resize_batch,
    resize_crop_batch,
)
from pixelcache.ml.video import (
    VideoDataset,
    VideoItem,
    VideoSample,
    read_clip,
    resize_crop_video_batch,
)

__all__ = [
    "CACHE_FORMAT_VERSION",
    "BucketBatchSampler",
    "CacheCorruptionError",
    "CacheKey",
    "DatasetItem",
    "ImageDataset",
    "ImageSample",
    "PreprocessedCache",
    "SourceFileChangedError",
    "VideoDataset",
    "VideoItem",
    "VideoSample",
    "choose_bucket",
    "frame_offsets",
    "normalize_batch",
    "prepare_vae_batch",
    "read_clip",
    "resize_batch",
    "resize_crop_batch",
    "resize_crop_video_batch",
]
