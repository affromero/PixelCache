from typing import overload

import torch
from jaxtyping import Bool, Float

from pixelcache.ml.cache import CACHE_FORMAT_VERSION as CACHE_FORMAT_VERSION
from pixelcache.ml.cache import CacheCorruptionError as CacheCorruptionError
from pixelcache.ml.cache import CacheKey as CacheKey
from pixelcache.ml.cache import PreprocessedCache as PreprocessedCache
from pixelcache.ml.dataset import BucketBatchSampler as BucketBatchSampler
from pixelcache.ml.dataset import DatasetItem as DatasetItem
from pixelcache.ml.dataset import ImageDataset as ImageDataset
from pixelcache.ml.dataset import ImageSample as ImageSample
from pixelcache.ml.diffusion import frame_offsets as frame_offsets
from pixelcache.ml.diffusion import prepare_vae_batch as prepare_vae_batch
from pixelcache.ml.geometry import choose_bucket as choose_bucket
from pixelcache.ml.io import SourceFileChangedError as SourceFileChangedError
from pixelcache.ml.transforms import normalize_batch as normalize_batch
from pixelcache.ml.video import VideoDataset as VideoDataset
from pixelcache.ml.video import VideoItem as VideoItem
from pixelcache.ml.video import VideoSample as VideoSample
from pixelcache.ml.video import read_clip as read_clip
from pixelcache.tools.image import ImageSize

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

@overload
def resize_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: None = ...,
) -> tuple[Float[torch.Tensor, "b c h1 w1"], None]: ...
@overload
def resize_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b 1 h w"],
) -> tuple[
    Float[torch.Tensor, "b c h1 w1"], Bool[torch.Tensor, "b 1 h1 w1"]
]: ...
@overload
def resize_crop_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: None = ...,
) -> tuple[Float[torch.Tensor, "b c h1 w1"], None]: ...
@overload
def resize_crop_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b 1 h w"],
) -> tuple[
    Float[torch.Tensor, "b c h1 w1"], Bool[torch.Tensor, "b 1 h1 w1"]
]: ...
@overload
def resize_crop_video_batch(
    videos: Float[torch.Tensor, "b t c h w"],
    size: ImageSize,
    masks: None = ...,
) -> tuple[Float[torch.Tensor, "b t c h1 w1"], None]: ...
@overload
def resize_crop_video_batch(
    videos: Float[torch.Tensor, "b t c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b t 1 h w"],
) -> tuple[
    Float[torch.Tensor, "b t c h1 w1"],
    Bool[torch.Tensor, "b t 1 h1 w1"],
]: ...
