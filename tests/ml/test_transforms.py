"""Behavioral tests for pure Torch ML batch transforms."""

from __future__ import annotations

import pytest
import torch
from numpy.testing import assert_, assert_equal

from pixelcache import (
    ImageSize,
    normalize_batch,
    resize_batch,
    resize_crop_batch,
)
from pixelcache.ml.geometry import (
    compute_center_crop_offset,
    compute_cover_size,
)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16],
)
def test_resize_batch_preserves_dtype_device_and_gradients(
    dtype: torch.dtype,
) -> None:
    """Resize images and masks without moving data or detaching gradients."""
    images = torch.linspace(
        0.05, 0.95, steps=2 * 3 * 13 * 19, dtype=dtype
    ).reshape(2, 3, 13, 19)
    images.requires_grad_()
    masks = torch.zeros((2, 1, 13, 19), dtype=torch.bool)
    masks[0, 0, :6, :10] = True
    masks[1, 0, 6:, 10:] = True

    out_images, out_masks = resize_batch(
        images,
        ImageSize(height=8, width=12),
        masks=masks,
    )
    assert_equal(out_images.shape, (2, 3, 8, 12))
    assert_equal(out_images.dtype, dtype)
    assert_equal(out_images.device, images.device)
    if out_masks is None:
        msg = "Expected out_masks to be present"
        raise AssertionError(msg)
    assert_equal(out_masks.shape, (2, 1, 8, 12))
    assert_equal(out_masks.dtype, torch.bool)
    assert_equal(out_masks.device, masks.device)

    torch.autograd.backward(out_images.float().sum())
    if images.grad is None:
        msg = "Expected images.grad to be present"
        raise AssertionError(msg)
    assert_equal(images.grad.dtype, dtype)
    assert_(bool(torch.isfinite(images.grad).all()))
    assert_(float(images.grad.float().abs().sum()) > 0.0)


def test_resize_batch_without_masks_returns_none_mask() -> None:
    """Return no mask when the caller supplies only images."""
    images = torch.rand((2, 3, 10, 14), dtype=torch.float32)
    out_images, out_masks = resize_batch(images, ImageSize(height=6, width=8))
    assert_equal(out_images.shape, (2, 3, 6, 8))
    assert_(out_masks is None)


def test_resize_crop_batch_handles_odd_ratios_and_aligned_masks() -> None:
    """Keep the center crop aligned when the aspect ratio is uneven."""
    images = torch.zeros((1, 3, 7, 21), dtype=torch.float32)
    images[:, :, :, 7:14] = 1.0
    masks = torch.zeros((1, 1, 7, 21), dtype=torch.bool)
    masks[:, :, :, 7:14] = True

    target = ImageSize(height=10, width=10)
    cover = compute_cover_size(ImageSize(height=7, width=21), target)
    assert_equal(cover, ImageSize(height=10, width=30))
    assert_equal(compute_center_crop_offset(cover, target), (0, 10))

    cropped_images, cropped_masks = resize_crop_batch(
        images,
        target,
        masks=masks,
    )
    assert_equal(cropped_images.shape, (1, 3, 10, 10))
    if cropped_masks is None:
        msg = "Expected cropped_masks to be present"
        raise AssertionError(msg)
    assert_equal(cropped_masks.shape, (1, 1, 10, 10))
    assert_(bool(cropped_masks.all()))
    assert_(float(cropped_images.mean()) > 0.9)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16],
)
def test_resize_crop_batch_and_normalize_preserve_gradients(
    dtype: torch.dtype,
) -> None:
    """Backpropagate through cropping and channel normalization."""
    images = torch.linspace(
        0.1, 0.9, steps=2 * 3 * 15 * 9, dtype=dtype
    ).reshape(2, 3, 15, 9)
    images.requires_grad_()

    cropped, mask_out = resize_crop_batch(
        images,
        ImageSize(height=8, width=8),
    )
    assert_(mask_out is None)
    normalized = normalize_batch(
        cropped,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    assert_equal(normalized.shape, (2, 3, 8, 8))
    assert_equal(normalized.dtype, dtype)
    assert_equal(normalized.device, images.device)

    torch.autograd.backward(normalized.float().square().mean())
    if images.grad is None:
        msg = "Expected images.grad to be present"
        raise AssertionError(msg)
    assert_equal(images.grad.dtype, dtype)
    assert_(bool(torch.isfinite(images.grad).all()))
    assert_(float(images.grad.float().abs().sum()) > 0.0)


def test_normalize_batch_computes_exact_channel_statistics() -> None:
    """Compare normalization with the expected per-channel values."""
    images = torch.tensor(
        [[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]],
        dtype=torch.float32,
    )
    out = normalize_batch(images, mean=(1.0, 2.0, 3.0), std=(2.0, 4.0, 5.0))
    expected = torch.tensor(
        [[[[0.0, 0.5]], [[0.25, 0.5]], [[0.4, 0.6]]]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    "dtype", [None, torch.float16, torch.bfloat16, torch.float64]
)
def test_normalization_scales_bytes_before_channel_statistics(
    dtype: torch.dtype | None,
) -> None:
    """Scale byte pixels to unit range before applying channel statistics."""
    pixels = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16)
    images = pixels.expand(2, 3, 16, 16).transpose(2, 3)
    before = images.clone()
    mean = [0.1, 0.4, 0.6]
    std = [0.2, 0.8, 0.3]
    output = normalize_batch(images, mean, std, dtype=dtype)
    precision = dtype or torch.float32
    reference = before.to(precision) / 255
    reference = (
        reference - torch.tensor(mean, dtype=precision)[None, :, None, None]
    ) / torch.tensor(std, dtype=precision)[None, :, None, None]
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(images, before, rtol=0, atol=0)


def test_normalization_preserves_input_and_gradient_across_dtypes() -> None:
    """Keep the input intact and propagate gradients through dtype changes."""
    images = torch.rand(2, 1, 8, 8, requires_grad=True)
    before = images.detach().clone()
    output = normalize_batch(images, [0.5], [0.25], dtype=torch.float64)
    torch.autograd.backward(output.sum())
    torch.testing.assert_close(output, (before.double() - 0.5) / 0.25)
    torch.testing.assert_close(images.grad, torch.full_like(images, 4))
    torch.testing.assert_close(images, before, rtol=0, atol=0)
    with pytest.raises(ValueError, match="dtype"):
        normalize_batch(images, [0.5], [0.25], dtype=torch.uint8)


def test_transforms_validate_inputs() -> None:
    """Reject invalid shapes, mask alignment and normalization parameters."""
    images = torch.zeros((2, 3, 8, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="non-empty"):
        resize_batch(images[:0], ImageSize(height=4, width=4))

    wrong_mask = torch.zeros((2, 1, 4, 8), dtype=torch.bool)
    with pytest.raises((ValueError, TypeError)):
        resize_batch(images, ImageSize(height=4, width=4), masks=wrong_mask)

    with pytest.raises(ValueError, match="channel count"):
        normalize_batch(images, mean=(0.5, 0.5), std=(0.5, 0.5))

    with pytest.raises(ValueError, match="positive"):
        normalize_batch(images, mean=(0.5, 0.5, 0.5), std=(0.5, 0.0, 0.5))


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device not available",
)
def test_transforms_preserve_cuda_device_and_reject_mismatch() -> None:
    """Keep GPU results on CUDA and reject mixed devices."""
    device = torch.device("cuda")
    images = torch.rand(
        (2, 3, 12, 16),
        dtype=torch.float16,
        device=device,
        requires_grad=True,
    )
    masks = torch.ones((2, 1, 12, 16), dtype=torch.bool, device=device)
    out_images, out_masks = resize_crop_batch(
        images,
        ImageSize(height=8, width=8),
        masks=masks,
    )
    assert_equal(out_images.device.type, "cuda")
    assert_equal(out_images.dtype, torch.float16)
    if out_masks is None:
        msg = "Expected out_masks to be present"
        raise AssertionError(msg)
    assert_equal(out_masks.device.type, "cuda")
    normalized = normalize_batch(
        out_images,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    assert_equal(normalized.device.type, "cuda")
    assert_equal(normalized.dtype, torch.float16)
    torch.autograd.backward(normalized.float().sum())
    if images.grad is None:
        msg = "Expected images.grad to be present"
        raise AssertionError(msg)
    assert_equal(images.grad.device.type, "cuda")

    cpu_mask = torch.ones((2, 1, 12, 16), dtype=torch.bool)
    with pytest.raises(ValueError, match="same device"):
        resize_batch(images, ImageSize(height=8, width=8), masks=cpu_mask)
