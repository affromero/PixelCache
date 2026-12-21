from importlib.metadata import version

from klogr import DEFAULT_VERBOSITY, LoggingRich, get_logger

from pixelcache._collections import HashableDict, HashableList
from pixelcache._types import BoundingBox, ImageCrop, Points
from pixelcache.core import HashableImage
from pixelcache.ml import (
    CACHE_FORMAT_VERSION,
    BucketBatchSampler,
    CacheCorruptionError,
    CacheKey,
    DatasetItem,
    ImageDataset,
    ImageSample,
    PreprocessedCache,
    SourceFileChangedError,
    VideoDataset,
    VideoItem,
    VideoSample,
    choose_bucket,
    frame_offsets,
    normalize_batch,
    prepare_vae_batch,
    read_clip,
    resize_batch,
    resize_crop_batch,
    resize_crop_video_batch,
)
from pixelcache.tools.cache import pseudo_hash
from pixelcache.tools.image import (
    ImageSize,
)
from pixelcache.tools.text import display_string
from pixelcache.tools.utils import seed_everything

__version__ = version("pixelcache")


__all__ = [
    "CACHE_FORMAT_VERSION",
    "DEFAULT_VERBOSITY",
    "BoundingBox",
    "BucketBatchSampler",
    "CacheCorruptionError",
    "CacheKey",
    "DatasetItem",
    "HashableDict",
    "HashableImage",
    "HashableList",
    "ImageCrop",
    "ImageDataset",
    "ImageSample",
    "ImageSize",
    "LoggingRich",
    "Points",
    "PreprocessedCache",
    "SourceFileChangedError",
    "VideoDataset",
    "VideoItem",
    "VideoSample",
    "choose_bucket",
    "display_string",
    "frame_offsets",
    "get_logger",
    "normalize_batch",
    "prepare_vae_batch",
    "pseudo_hash",
    "read_clip",
    "resize_batch",
    "resize_crop_batch",
    "resize_crop_video_batch",
    "seed_everything",
]
