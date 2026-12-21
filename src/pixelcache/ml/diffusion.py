"""Diffusion video VAE batch preparation and frame-offset helpers."""

import math
from fractions import Fraction

import torch
from beartype import beartype
from jaxtyping import Float, UInt8, jaxtyped


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that `value` is a positive integer excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_positive_fps(value: float, name: str) -> Fraction:
    """Validate a positive finite frame rate and convert it to a Fraction."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        msg = f"{name} must be a positive finite number, got {value!r}"
        raise ValueError(msg)
    return Fraction(str(value))


@jaxtyped(typechecker=beartype)
def prepare_vae_batch(
    videos: Float[torch.Tensor, "b t 3 h w"]
    | UInt8[torch.Tensor, "b t 3 h w"],
    *,
    temporal_factor: int,
    spatial_factor: int,
    dtype: torch.dtype | None = None,
) -> Float[torch.Tensor, "b 3 t h w"]:
    """Convert BTCHW RGB clips to contiguous BCTHW floats in [-1, 1].

    Values are not range-checked to avoid device synchronization. Supports
    single images as `T = 1` and preserves device and autograd without
    mutating `videos`.

    Args:
        videos: RGB tensor of shape `(B, T, 3, H, W)` with floats in
            `[0, 1]` or uint8 RGB in `[0, 255]`.
        temporal_factor: Positive causal temporal downsampling factor requiring
            `(T - 1) % temporal_factor == 0`.
        spatial_factor: Positive spatial downsampling factor requiring `H` and
            `W` to be multiples of `spatial_factor`.
        dtype: Output precision. Defaults to the input floating dtype or
            float32 for uint8 input.

    Returns:
        Contiguous tensor of shape `(B, 3, T, H, W)` scaled to `[-1, 1]`.

    Raises:
        ValueError: If `videos` is empty, factors are not positive integers, or
            temporal/spatial dimensions do not match the VAE factors.

    """
    _validate_positive_int(temporal_factor, "temporal_factor")
    _validate_positive_int(spatial_factor, "spatial_factor")
    if videos.numel() == 0:
        msg = f"videos must be non-empty, got shape {tuple(videos.shape)}"
        raise ValueError(msg)
    _, frames, _, height, width = videos.shape
    if (frames - 1) % temporal_factor != 0:
        msg = (
            f"Frame count {frames} must satisfy "
            f"(T - 1) % {temporal_factor} == 0"
        )
        raise ValueError(msg)
    if height % spatial_factor != 0 or width % spatial_factor != 0:
        msg = (
            f"Spatial dimensions ({height}, {width}) must be multiples "
            f"of spatial_factor={spatial_factor}"
        )
        raise ValueError(msg)
    if dtype is not None and dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        msg = "dtype must be float16, bfloat16, float32 or float64"
        raise ValueError(msg)
    is_byte = videos.dtype == torch.uint8
    output = videos.transpose(1, 2).to(
        dtype=dtype or (torch.float32 if is_byte else videos.dtype),
        copy=True,
        memory_format=torch.contiguous_format,
    )
    if is_byte:
        return output.sub_(127.5).div_(127.5)
    return output.mul_(2.0).sub_(1.0)


def frame_offsets(
    clip_length: int,
    *,
    source_fps: float,
    target_fps: float | None = None,
    frame_stride: int = 1,
) -> tuple[int, ...]:
    """Compute zero-based frame offsets for constant-rate video clips.

    By default, returns `clip_length` offsets spaced by `frame_stride`. When
    `target_fps` is provided, requires `frame_stride == 1` and maps each output
    index to the nearest source frame using exact rational arithmetic with
    half-up tie breaking to prevent cumulative drift. Intended for
    constant-rate sources only.

    Args:
        clip_length: Positive number of output frames to sample.
        source_fps: Positive finite source frame rate (int or float).
        target_fps: Optional positive finite target frame rate not exceeding
            `source_fps`.
        frame_stride: Positive integer stride between sampled frames when
            `target_fps` is `None`.

    Returns:
        Tuple of `clip_length` non-negative frame offsets starting at `0`.

    Raises:
        ValueError: If any argument is invalid, `target_fps` exceeds
            `source_fps`, or `frame_stride != 1` when `target_fps` is set.

    """
    length = _validate_positive_int(clip_length, "clip_length")
    stride = _validate_positive_int(frame_stride, "frame_stride")
    source_rate = _validate_positive_fps(source_fps, "source_fps")
    if target_fps is None:
        return tuple(idx * stride for idx in range(length))
    target_rate = _validate_positive_fps(target_fps, "target_fps")
    if stride != 1:
        msg = (
            f"frame_stride must be 1 when target_fps is provided, got {stride}"
        )
        raise ValueError(msg)
    if target_rate > source_rate:
        msg = (
            f"target_fps ({target_fps}) must not exceed "
            f"source_fps ({source_fps}); upsampling is not supported"
        )
        raise ValueError(msg)
    ratio = source_rate / target_rate
    num = ratio.numerator
    den = ratio.denominator
    return tuple((2 * idx * num + den) // (2 * den) for idx in range(length))
