"""RNG-free PyTorch batch transforms for ML training and inference."""

import math
from collections.abc import Sequence

import torch
from beartype import beartype
from jaxtyping import Bool, Float, UInt8, jaxtyped

from pixelcache.ml.geometry import (
    compute_center_crop_offset,
    compute_cover_size,
    validate_positive_int_size,
)
from pixelcache.tools.image import ImageSize, resize_image


@jaxtyped(typechecker=beartype)
def _validate_batch_inputs(
    images: Float[torch.Tensor, "b c h w"],
    masks: Bool[torch.Tensor, "b 1 h w"] | None,
) -> None:
    """Validate batch tensor shapes and device alignment.

    Args:
        images: Input floating image batch of shape `(B, C, H, W)`.
        masks: Optional boolean mask batch of shape `(B, 1, H, W)`.

    Raises:
        ValueError: If `images` is empty or `masks` does not match `images` in
            batch size, spatial shape, or device.

    """
    if images.numel() == 0:
        msg = f"images must be non-empty, got shape {tuple(images.shape)}"
        raise ValueError(msg)
    if masks is None:
        return
    if masks.device != images.device:
        msg = (
            "masks and images must reside on the same device: "
            f"got {masks.device} and {images.device}"
        )
        raise ValueError(msg)
    if (
        masks.shape[0] != images.shape[0]
        or masks.shape[-2:] != images.shape[-2:]
    ):
        msg = (
            "masks must align with images in batch and spatial dimensions: "
            f"got masks {tuple(masks.shape)} vs images {tuple(images.shape)}"
        )
        raise ValueError(msg)


@jaxtyped(typechecker=beartype)
def resize_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b 1 h w"] | None = None,
) -> tuple[
    Float[torch.Tensor, "b c h1 w1"],
    Bool[torch.Tensor, "b 1 h1 w1"] | None,
]:
    """Resize a floating BCHW batch and optional aligned boolean B1HW masks.

    Uses anti-aliased bilinear interpolation for images and `nearest-exact`
    interpolation for boolean masks, preserving device, dtype (including
    `float16` and `bfloat16`), and autograd gradients.

    Args:
        images: Input floating tensor of shape `(B, C, H, W)`.
        size: Target positive integer `ImageSize`.
        masks: Optional aligned boolean tensor of shape `(B, 1, H, W)`.

    Returns:
        Tuple `(resized_images, resized_masks)` where `resized_masks` is `None`
        if `masks` was `None`.

    """
    target = validate_positive_int_size(size)
    _validate_batch_inputs(images, masks)
    src_height, src_width = images.shape[-2], images.shape[-1]
    if src_height == target.height and src_width == target.width:
        return images, masks

    resized_images = resize_image(
        images,
        target,
        mode="bilinear",
        antialias=True,
    )
    resized_masks: Bool[torch.Tensor, "b 1 h1 w1"] | None = None
    if masks is not None:
        resized_masks = resize_image(
            masks,
            target,
            mode="nearest-exact",
            antialias=False,
        )
    return resized_images, resized_masks


@jaxtyped(typechecker=beartype)
def resize_crop_batch(
    images: Float[torch.Tensor, "b c h w"],
    size: ImageSize,
    masks: Bool[torch.Tensor, "b 1 h w"] | None = None,
) -> tuple[
    Float[torch.Tensor, "b c h1 w1"],
    Bool[torch.Tensor, "b 1 h1 w1"] | None,
]:
    """Resize to cover `size` while preserving aspect ratio, then center crop.

    Args:
        images: Input floating tensor of shape `(B, C, H, W)`.
        size: Target positive integer `ImageSize`.
        masks: Optional aligned boolean tensor of shape `(B, 1, H, W)`.

    Returns:
        Tuple `(cropped_images, cropped_masks)` at exact shape `size`, where
        `cropped_masks` is `None` if `masks` was `None`.

    """
    target = validate_positive_int_size(size)
    _validate_batch_inputs(images, masks)
    src_size = ImageSize(height=images.shape[-2], width=images.shape[-1])
    cover = compute_cover_size(src_size, target)
    resized_images, resized_masks = resize_batch(images, cover, masks=masks)
    top, left = compute_center_crop_offset(cover, target)
    bottom = top + target.height
    right = left + target.width
    cropped_images = resized_images[:, :, top:bottom, left:right]
    cropped_masks = (
        None
        if resized_masks is None
        else resized_masks[:, :, top:bottom, left:right]
    )
    return cropped_images, cropped_masks


def normalization_dtype(
    source: torch.dtype, dtype: torch.dtype | None
) -> torch.dtype:
    """Choose the floating output type shared by image and video normalization."""
    if dtype is None:
        return torch.float32 if source == torch.uint8 else source
    if dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        msg = "dtype must be float16, bfloat16, float32 or float64"
        raise ValueError(msg)
    return dtype


@jaxtyped(typechecker=beartype)
def normalize_batch(
    images: Float[torch.Tensor, "b c h w"] | UInt8[torch.Tensor, "b c h w"],
    mean: Sequence[float],
    std: Sequence[float],
    *,
    dtype: torch.dtype | None = None,
) -> Float[torch.Tensor, "b c h w"]:
    """Normalize a BCHW batch channel-wise on its current device.

    Computes `(images - mean) / std` after scaling byte inputs to [0, 1].
    Preserves autograd gradients and leaves the input unchanged.

    Args:
        images: Floating or uint8 tensor of shape `(B, C, H, W)`.
        mean: Per-channel mean sequence of length `C`.
        std: Per-channel positive standard deviation sequence of length `C`.
        dtype: Defaults to float32 for bytes and the input dtype for floats.

    Returns:
        Normalized floating tensor with the same shape and device.

    Raises:
        ValueError: If `images` is empty, `mean` or `std` lengths do not match
            channel count `C`, values are non-finite, or any `std <= 0`.

    """
    if images.numel() == 0:
        msg = f"images must be non-empty, got shape {tuple(images.shape)}"
        raise ValueError(msg)
    channels = images.shape[1]
    if len(mean) != channels or len(std) != channels:
        msg = (
            f"mean and std lengths ({len(mean)}, {len(std)}) must match "
            f"channel count {channels}"
        )
        raise ValueError(msg)
    mean_vals = [float(v) for v in mean]
    std_vals = [float(v) for v in std]
    if not all(math.isfinite(v) for v in mean_vals):
        msg = f"mean values must be finite, got {mean_vals}"
        raise ValueError(msg)
    if not all(math.isfinite(v) and v > 0.0 for v in std_vals):
        msg = f"std values must be finite and positive, got {std_vals}"
        raise ValueError(msg)
    precision = normalization_dtype(images.dtype, dtype)
    mean_tensor = torch.tensor(
        mean_vals,
        dtype=precision,
        device=images.device,
    ).view(1, channels, 1, 1)
    std_tensor = torch.tensor(
        std_vals,
        dtype=precision,
        device=images.device,
    ).view(1, channels, 1, 1)
    if images.dtype == precision:
        return (images - mean_tensor).div_(std_tensor)
    output = images.to(dtype=precision)
    if images.dtype == torch.uint8:
        output.div_(255.0)
    return output.sub_(mean_tensor).div_(std_tensor)
