"""Tests for diffusion VAE batch preparation and frame-offset helpers."""

import math

import pytest
import torch
from numpy.testing import assert_, assert_equal

from pixelcache.ml.diffusion import frame_offsets, prepare_vae_batch


def test_prepare_vae_batch_layout_normalization_and_contiguity() -> None:
    """Convert BTCHW [0, 1] RGB clips to contiguous BCTHW [-1, 1]."""
    videos = torch.linspace(0.0, 1.0, steps=2 * 5 * 3 * 8 * 16).reshape(
        2,
        5,
        3,
        8,
        16,
    )
    videos[0, 0, 0, 0, 0] = 0.0
    videos[0, 0, 1, 0, 0] = 0.5
    videos[0, 0, 2, 0, 0] = 1.0

    out = prepare_vae_batch(videos, temporal_factor=4, spatial_factor=8)

    assert_equal(out.shape, (2, 3, 5, 8, 16))
    assert_(out.is_contiguous())
    expected = videos.permute(0, 2, 1, 3, 4) * 2.0 - 1.0
    assert_(torch.allclose(out, expected))
    assert_(out[0, 0, 0, 0, 0].item() == pytest.approx(-1.0))
    assert_(out[0, 1, 0, 0, 0].item() == pytest.approx(0.0))
    assert_(out[0, 2, 0, 0, 0].item() == pytest.approx(1.0))


@pytest.mark.parametrize(
    ("temporal_factor", "spatial_factor", "frames"),
    [
        (4, 8, 1),
        (4, 8, 5),
        (4, 8, 9),
        (4, 8, 13),
        (8, 16, 1),
        (8, 16, 9),
        (8, 16, 17),
    ],
)
def test_prepare_vae_batch_accepts_causal_temporal_and_single_image(
    temporal_factor: int,
    spatial_factor: int,
    frames: int,
) -> None:
    """Accept 4n+1, 8n+1, and single-image T=1 causal VAE shapes."""
    videos = torch.zeros(
        (1, frames, 3, spatial_factor, spatial_factor * 2),
        dtype=torch.float32,
    )
    out = prepare_vae_batch(
        videos,
        temporal_factor=temporal_factor,
        spatial_factor=spatial_factor,
    )
    assert_equal(out.shape, (1, 3, frames, spatial_factor, spatial_factor * 2))
    assert_(out.is_contiguous())


@pytest.mark.parametrize(
    ("temporal_factor", "frames"),
    [
        (4, 2),
        (4, 4),
        (4, 6),
        (8, 5),
        (8, 8),
        (8, 10),
    ],
)
def test_prepare_vae_batch_rejects_invalid_temporal_lengths(
    temporal_factor: int,
    frames: int,
) -> None:
    """Reject frame counts that violate (T - 1) % temporal_factor == 0."""
    videos = torch.zeros((1, frames, 3, 8, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="Frame count"):
        prepare_vae_batch(
            videos,
            temporal_factor=temporal_factor,
            spatial_factor=8,
        )


@pytest.mark.parametrize(
    ("height", "width", "spatial_factor"),
    [
        (12, 16, 8),
        (16, 10, 8),
        (16, 24, 16),
    ],
)
def test_prepare_vae_batch_rejects_invalid_spatial_dimensions(
    height: int,
    width: int,
    spatial_factor: int,
) -> None:
    """Reject height or width not divisible by spatial_factor."""
    videos = torch.zeros((1, 5, 3, height, width), dtype=torch.float32)
    with pytest.raises(ValueError, match="Spatial dimensions"):
        prepare_vae_batch(
            videos,
            temporal_factor=4,
            spatial_factor=spatial_factor,
        )


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_prepare_vae_batch_preserves_dtype_and_device(
    dtype: torch.dtype,
) -> None:
    """Preserve floating dtype and device without upcasting."""
    videos = torch.full((2, 5, 3, 8, 8), 0.75, dtype=dtype)
    out = prepare_vae_batch(videos, temporal_factor=4, spatial_factor=8)
    assert_equal(out.dtype, dtype)
    assert_equal(out.device, videos.device)
    assert_(out.is_contiguous())
    assert_(torch.allclose(out, torch.full_like(out, 0.5)))


def test_prepare_vae_batch_preserves_autograd_gradients() -> None:
    """Backpropagate gradients through layout and normalization."""
    videos = torch.rand(
        (2, 5, 3, 8, 16),
        dtype=torch.float32,
        requires_grad=True,
    )

    out = prepare_vae_batch(videos, temporal_factor=4, spatial_factor=8)
    torch.autograd.backward(out.sum())

    if videos.grad is None:
        msg = "Expected videos.grad to be present"
        raise AssertionError(msg)
    assert_(torch.allclose(videos.grad, torch.full_like(videos, 2.0)))


def test_prepare_vae_batch_does_not_mutate_or_alias_inputs() -> None:
    """Verify T=1 contiguous and noncontiguous inputs are not mutated."""
    single = torch.rand((2, 1, 3, 8, 8), dtype=torch.float32)
    single_copy = single.clone()
    out_single = prepare_vae_batch(single, temporal_factor=4, spatial_factor=8)
    torch.testing.assert_close(single, single_copy, rtol=0, atol=0)
    out_single.zero_()
    torch.testing.assert_close(single, single_copy, rtol=0, atol=0)

    noncontig = torch.rand((2, 5, 3, 16, 8), dtype=torch.float32).transpose(
        -1,
        -2,
    )
    assert_(not noncontig.is_contiguous())
    noncontig_copy = noncontig.clone()
    out_noncontig = prepare_vae_batch(
        noncontig,
        temporal_factor=4,
        spatial_factor=8,
    )
    assert_(out_noncontig.is_contiguous())
    torch.testing.assert_close(noncontig, noncontig_copy, rtol=0, atol=0)
    out_noncontig.zero_()
    torch.testing.assert_close(noncontig, noncontig_copy, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (0, 5, 3, 8, 8),
        (1, 0, 3, 8, 8),
        (1, 5, 3, 0, 8),
        (1, 5, 3, 8, 0),
    ],
)
def test_prepare_vae_batch_rejects_empty_tensors(
    shape: tuple[int, int, int, int, int],
) -> None:
    """Reject empty input tensors."""
    videos = torch.empty(shape, dtype=torch.float32)
    with pytest.raises(ValueError, match="non-empty"):
        prepare_vae_batch(videos, temporal_factor=4, spatial_factor=8)


@pytest.mark.parametrize(
    ("temporal_factor", "spatial_factor"),
    [
        (0, 8),
        (-4, 8),
        (True, 8),
        (False, 8),
        (4, 0),
        (4, -8),
        (4, True),
        (4, False),
    ],
)
def test_prepare_vae_batch_rejects_invalid_factors(
    temporal_factor: int,
    spatial_factor: int,
) -> None:
    """Reject non-positive and boolean temporal or spatial factors."""
    videos = torch.zeros((1, 5, 3, 8, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="positive integer"):
        prepare_vae_batch(
            videos,
            temporal_factor=temporal_factor,
            spatial_factor=spatial_factor,
        )


@pytest.mark.parametrize(
    "dtype",
    [None, torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_byte_vae_batch_maps_every_level_without_mutating_input(
    dtype: torch.dtype | None,
) -> None:
    """Check all 256 byte levels and preserve the original clip."""
    levels = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 1, 16, 16)
    video = levels.expand(2, 5, 3, 16, 16).transpose(-1, -2)
    original = video.clone()
    result = prepare_vae_batch(
        video, temporal_factor=4, spatial_factor=8, dtype=dtype
    )
    reference = original.double().transpose(1, 2).div(255).mul(2).sub(1)
    assert_(result.is_contiguous())
    assert_equal(result.dtype, dtype or torch.float32)
    torch.testing.assert_close(result, reference.to(result.dtype))
    torch.testing.assert_close(video, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_byte_batch_stays_on_accelerator(device: str) -> None:
    """Keep the normalized clip on the input accelerator."""
    video = torch.randint(256, (2, 5, 3, 16, 32), dtype=torch.uint8)
    result = prepare_vae_batch(
        video.to(device),
        temporal_factor=4,
        spatial_factor=16,
        dtype=torch.float16,
    )
    assert_equal(result.device.type, device)
    assert_(result.is_contiguous())
    reference = video.transpose(1, 2).float().div(127.5).sub(1)
    torch.testing.assert_close(result.cpu(), reference.half())


def test_vae_precision_conversion_preserves_gradients() -> None:
    """Propagate gradients through precision changes and layout conversion."""
    video = torch.rand((1, 1, 3, 4, 4), requires_grad=True)
    result = prepare_vae_batch(
        video, temporal_factor=4, spatial_factor=4, dtype=torch.float64
    )
    torch.autograd.backward(result.sum())
    torch.testing.assert_close(result, video.double().transpose(1, 2) * 2 - 1)
    torch.testing.assert_close(video.grad, torch.full_like(video, 2))
    with pytest.raises(ValueError, match="dtype"):
        prepare_vae_batch(
            video, temporal_factor=4, spatial_factor=4, dtype=torch.uint8
        )


def test_prepare_vae_batch_rejects_wrong_channels_rank_or_dtype() -> None:
    """Reject non-RGB channels, non-5D tensors, and unsupported dtypes."""
    with pytest.raises(TypeError):
        prepare_vae_batch(
            torch.zeros((1, 5, 4, 8, 8), dtype=torch.float32),
            temporal_factor=4,
            spatial_factor=8,
        )
    with pytest.raises(TypeError):
        prepare_vae_batch(
            torch.zeros((1, 3, 8, 8), dtype=torch.float32),
            temporal_factor=4,
            spatial_factor=8,
        )
    with pytest.raises(TypeError):
        prepare_vae_batch(
            torch.zeros((1, 5, 3, 8, 8), dtype=torch.int16),
            temporal_factor=4,
            spatial_factor=8,
        )


def test_frame_offsets_default_stride() -> None:
    """Return zero-based evenly spaced offsets when target_fps is omitted."""
    assert_equal(frame_offsets(5, source_fps=30), (0, 1, 2, 3, 4))
    assert_equal(
        frame_offsets(4, source_fps=30.0, frame_stride=3), (0, 3, 6, 9)
    )
    assert_equal(frame_offsets(1, source_fps=24, frame_stride=5), (0,))


def test_frame_offsets_30_to_16_fps_int_and_float() -> None:
    """Map 30 fps to 16 fps identically for int and float frame rates."""
    expected = (
        0,
        2,
        4,
        6,
        8,
        9,
        11,
        13,
        15,
        17,
        19,
        21,
        23,
        24,
        26,
        28,
        30,
    )
    assert_equal(frame_offsets(17, source_fps=30, target_fps=16), expected)
    assert_equal(frame_offsets(17, source_fps=30.0, target_fps=16.0), expected)
    assert_equal(frame_offsets(17, source_fps=30, target_fps=16.0), expected)


def test_frame_offsets_explicit_half_up_ties() -> None:
    """Break exact half ties upward rather than round-half-to-even."""
    assert_equal(frame_offsets(4, source_fps=3, target_fps=2), (0, 2, 3, 5))
    assert_equal(frame_offsets(4, source_fps=5, target_fps=2), (0, 3, 5, 8))
    offsets_30_16 = frame_offsets(13, source_fps=30, target_fps=16)
    assert_equal(offsets_30_16[4], 8)
    assert_equal(offsets_30_16[12], 23)


def test_frame_offsets_no_cumulative_drift() -> None:
    """Maintain exact rational alignment without drift over long clips."""
    offsets = frame_offsets(16001, source_fps=30, target_fps=16)
    assert_equal(offsets[0], 0)
    assert_equal(offsets[1600], 3000)
    assert_equal(offsets[-1], 30000)
    assert_(all(offsets[idx + 8] - offsets[idx] == 15 for idx in range(1600)))

    decimal_offsets = frame_offsets(1000, source_fps=29.97, target_fps=14.985)
    assert_equal(decimal_offsets, tuple(range(0, 2000, 2)))
    assert_equal(
        frame_offsets(6, source_fps=29.97, target_fps=29.97),
        (
            0,
            1,
            2,
            3,
            4,
            5,
        ),
    )


def test_frame_offsets_rejects_upsampling_and_stride_conflict() -> None:
    """Reject upsampling and non-unit frame_stride with target_fps."""
    with pytest.raises(ValueError, match="upsampling"):
        frame_offsets(5, source_fps=16, target_fps=30)
    with pytest.raises(ValueError, match="upsampling"):
        frame_offsets(5, source_fps=24.0, target_fps=24.1)
    with pytest.raises(ValueError, match="frame_stride must be 1"):
        frame_offsets(5, source_fps=30, target_fps=15, frame_stride=2)


@pytest.mark.parametrize(
    ("clip_length", "source_fps", "target_fps", "frame_stride"),
    [
        (0, 30, None, 1),
        (-3, 30, None, 1),
        (True, 30, None, 1),
        (False, 30, None, 1),
        (4, 30, None, 0),
        (4, 30, None, -1),
        (4, 30, None, True),
        (4, 30, None, False),
        (4, 0, None, 1),
        (4, -30.0, None, 1),
        (4, math.nan, None, 1),
        (4, math.inf, None, 1),
        (4, -math.inf, None, 1),
        (4, True, None, 1),
        (4, False, None, 1),
        (4, 30, 0, 1),
        (4, 30, -16.0, 1),
        (4, 30, math.nan, 1),
        (4, 30, math.inf, 1),
        (4, 30, -math.inf, 1),
        (4, 30, True, 1),
        (4, 30, False, 1),
    ],
)
def test_frame_offsets_rejects_invalid_inputs(
    clip_length: int,
    source_fps: float,
    target_fps: float | None,
    frame_stride: int,
) -> None:
    """Reject non-positive, non-finite, and boolean inputs."""
    with pytest.raises(ValueError, match="must be a positive"):
        frame_offsets(
            clip_length,
            source_fps=source_fps,
            target_fps=target_fps,
            frame_stride=frame_stride,
        )
