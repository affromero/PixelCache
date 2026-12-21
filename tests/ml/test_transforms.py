"""Behavioral tests for pure Torch ML batch transforms."""

from __future__ import annotations

import pytest
import torch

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
    assert out_images.shape == (2, 3, 8, 12)
    assert out_images.dtype == dtype
    assert out_images.device == images.device
    assert out_masks is not None
    assert out_masks.shape == (2, 1, 8, 12)
    assert out_masks.dtype == torch.bool
    assert out_masks.device == masks.device

    out_images.float().sum().backward()
    assert images.grad is not None
    assert images.grad.dtype == dtype
    assert bool(torch.isfinite(images.grad).all())
    assert float(images.grad.float().abs().sum()) > 0.0


def test_resize_batch_without_masks_returns_none_mask() -> None:
    images = torch.rand((2, 3, 10, 14), dtype=torch.float32)
    out_images, out_masks = resize_batch(images, ImageSize(height=6, width=8))
    assert out_images.shape == (2, 3, 6, 8)
    assert out_masks is None


def test_resize_crop_batch_handles_odd_ratios_and_aligned_masks() -> None:
    images = torch.zeros((1, 3, 7, 21), dtype=torch.float32)
    images[:, :, :, 7:14] = 1.0
    masks = torch.zeros((1, 1, 7, 21), dtype=torch.bool)
    masks[:, :, :, 7:14] = True

    target = ImageSize(height=10, width=10)
    cover = compute_cover_size(ImageSize(height=7, width=21), target)
    assert cover == ImageSize(height=10, width=30)
    assert compute_center_crop_offset(cover, target) == (0, 10)

    cropped_images, cropped_masks = resize_crop_batch(
        images,
        target,
        masks=masks,
    )
    assert cropped_images.shape == (1, 3, 10, 10)
    assert cropped_masks is not None
    assert cropped_masks.shape == (1, 1, 10, 10)
    assert bool(cropped_masks.all())
    assert float(cropped_images.mean()) > 0.9


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16],
)
def test_resize_crop_batch_and_normalize_preserve_gradients(
    dtype: torch.dtype,
) -> None:
    images = torch.linspace(
        0.1, 0.9, steps=2 * 3 * 15 * 9, dtype=dtype
    ).reshape(2, 3, 15, 9)
    images.requires_grad_()

    cropped, mask_out = resize_crop_batch(
        images,
        ImageSize(height=8, width=8),
    )
    assert mask_out is None
    normalized = normalize_batch(
        cropped,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    assert normalized.shape == (2, 3, 8, 8)
    assert normalized.dtype == dtype
    assert normalized.device == images.device

    normalized.float().square().mean().backward()
    assert images.grad is not None
    assert images.grad.dtype == dtype
    assert bool(torch.isfinite(images.grad).all())
    assert float(images.grad.float().abs().sum()) > 0.0


def test_normalize_batch_computes_exact_channel_statistics() -> None:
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


def test_transforms_validate_inputs() -> None:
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
    assert out_images.device.type == "cuda"
    assert out_images.dtype == torch.float16
    assert out_masks is not None
    assert out_masks.device.type == "cuda"
    normalized = normalize_batch(
        out_images,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    assert normalized.device.type == "cuda"
    assert normalized.dtype == torch.float16
    normalized.float().sum().backward()
    assert images.grad is not None
    assert images.grad.device.type == "cuda"

    cpu_mask = torch.ones((2, 1, 12, 16), dtype=torch.bool)
    with pytest.raises(ValueError, match="same device"):
        resize_batch(images, ImageSize(height=8, width=8), masks=cpu_mask)
