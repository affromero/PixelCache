"""EXIF-aware image/mask I/O, hashing, and deterministic cover resizing."""

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, UInt8, jaxtyped
from klogr.path import path_exists, path_open, path_stat
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

from pixelcache.ml.geometry import validate_positive_int_size
from pixelcache.tools.image import ImageSize

EXIF_ORIENTATION_TAG = 274
EXIF_SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})
MASK_UINT8_THRESHOLD = 128
IMAGE_INTERPOLATION = "uint8_bilinear_antialias"
MASK_INTERPOLATION = "nearest-exact"
_HASH_CHUNK_BYTES = 65536


def validate_loader_output(
    output_dtype: torch.dtype,
    *,
    include_mask: bool = True,
    mask_paths: Iterable[Path | str | None] = (),
) -> None:
    """Reject options that would silently discard masks or change precision."""
    if output_dtype not in (torch.float32, torch.uint8):
        msg = "output_dtype must be torch.float32 or torch.uint8"
        raise ValueError(msg)
    if not isinstance(include_mask, bool):
        msg = "include_mask must be a boolean"
        raise TypeError(msg)
    if not include_mask and any(path is not None for path in mask_paths):
        msg = "include_mask=False cannot be used with mask_path"
        raise ValueError(msg)


@jaxtyped(typechecker=beartype)
def rgb_tensor(
    frames: UInt8[np.ndarray, "*batch h w 3"]
    | UInt8[torch.Tensor, "*batch 3 h w"],
    output_dtype: torch.dtype,
) -> Float[torch.Tensor, "*batch 3 h w"] | UInt8[torch.Tensor, "*batch 3 h w"]:
    """Convert channels-last arrays or channels-first decoder tensors."""
    if isinstance(frames, np.ndarray):
        # Flips have negative strides. Copy byte crops that would otherwise
        # retain the entire resized image or clip through a small view.
        cropped = (
            isinstance(frames.base, np.ndarray)
            and frames.base.nbytes > frames.nbytes
        )
        if any(stride < 0 for stride in frames.strides) or (
            output_dtype == torch.uint8
            and (cropped or not frames.flags.c_contiguous)
        ):
            frames = frames.copy()
        pixels = torch.from_numpy(frames).movedim(-1, -3)
    else:
        pixels = frames
    if output_dtype == torch.uint8:
        return pixels
    return pixels.to(
        dtype=torch.float32, memory_format=torch.contiguous_format
    ).div_(255.0)


class SourceFileChangedError(RuntimeError):
    """Raised when a source image or mask changes while a dataset is live."""


class FileFingerprint(BaseModel):
    """Immutable file stat snapshot used to detect live source changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    size_bytes: int
    mtime_ns: int


def stat_file_fingerprint(path: Path) -> FileFingerprint:
    """Capture `(size_bytes, mtime_ns)` for a local file.

    Args:
        path: Local file path to inspect.

    Returns:
        Immutable `FileFingerprint` for `path`.

    Raises:
        FileNotFoundError: If `path` does not exist.

    """
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Source file does not exist: {path}"
        raise FileNotFoundError(msg)
    stat_result = path_stat(path_str)
    return FileFingerprint(
        size_bytes=int(stat_result.st_size),
        mtime_ns=int(stat_result.st_mtime_ns),
    )


def verify_file_fingerprint(
    path: Path,
    expected: FileFingerprint,
) -> None:
    """Verify that `path` still matches its indexed file fingerprint.

    Args:
        path: Local file path to verify.
        expected: Fingerprint captured during dataset indexing.

    Raises:
        SourceFileChangedError: If `path` was removed or its size or
            modification time changed.

    """
    try:
        actual = stat_file_fingerprint(path)
    except OSError as exc:
        msg = f"Source file became unavailable while dataset is live: {path}"
        raise SourceFileChangedError(msg) from exc
    if actual != expected:
        msg = (
            f"Source file changed while dataset is live: {path} "
            f"(expected {expected}, got {actual})"
        )
        raise SourceFileChangedError(msg)


def sha256_file(path: Path) -> str:
    """Compute the full 64-character SHA-256 hex digest of a local file.

    Args:
        path: Local file path to hash.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        FileNotFoundError: If `path` does not exist.

    """
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Cannot hash missing file: {path}"
        raise FileNotFoundError(msg)
    hasher = hashlib.sha256()
    with path_open(path_str, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_image_header_size(path: Path) -> ImageSize:
    """Read EXIF-oriented image dimensions from file headers without decoding.

    Orientations 5 through 8 swap width and height.

    Args:
        path: Local image or mask path.

    Returns:
        Positive integer `ImageSize` reflecting post-EXIF orientation.

    Raises:
        FileNotFoundError: If `path` does not exist.

    """
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Image file does not exist: {path}"
        raise FileNotFoundError(msg)
    with path_open(path_str, "rb") as handle, Image.open(handle) as img:
        width, height = img.size
        orientation = img.getexif().get(EXIF_ORIENTATION_TAG, 1)
    if orientation in EXIF_SWAP_ORIENTATIONS:
        width, height = height, width
    return ImageSize(height=height, width=width)


@jaxtyped(typechecker=beartype)
def decode_rgb_uint8(path: Path) -> UInt8[np.ndarray, "h w 3"]:
    """Decode a local image as an EXIF-oriented RGB `uint8` array.

    Grayscale, palette, and RGBA inputs are all converted to 3-channel RGB.

    Args:
        path: Local image path.

    Returns:
        Contiguous `(H, W, 3)` `uint8` RGB NumPy array.

    Raises:
        FileNotFoundError: If `path` does not exist.
        RuntimeError: If EXIF transposition fails.

    """
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Image file does not exist: {path}"
        raise FileNotFoundError(msg)
    with path_open(path_str, "rb") as handle, Image.open(handle) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented is None:
            msg = f"Failed to apply EXIF orientation to image: {path}"
            raise RuntimeError(msg)
        rgb = oriented.convert("RGB")
        return np.array(rgb, dtype=np.uint8, copy=True)


@jaxtyped(typechecker=beartype)
def decode_mask_bool(path: Path) -> Bool[np.ndarray, "h w"]:
    """Decode a local mask as an EXIF-oriented boolean array (`>= 128`).

    Applies EXIF transposition matching RGB decoding, converts to 8-bit
    grayscale, and thresholds pixels at `>= 128`.

    Args:
        path: Local mask image path.

    Returns:
        Contiguous `(H, W)` boolean NumPy array.

    Raises:
        FileNotFoundError: If `path` does not exist.
        RuntimeError: If EXIF transposition fails.

    """
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Mask file does not exist: {path}"
        raise FileNotFoundError(msg)
    with path_open(path_str, "rb") as handle, Image.open(handle) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented is None:
            msg = f"Failed to apply EXIF orientation to mask: {path}"
            raise RuntimeError(msg)
        gray = oriented.convert("L")
        arr = np.array(gray, dtype=np.uint8, copy=True)
    return np.ascontiguousarray(arr >= MASK_UINT8_THRESHOLD, dtype=np.bool_)


@jaxtyped(typechecker=beartype)
def resize_uint8_batch(
    frames: UInt8[np.ndarray, "t h w 3"],
    cover: ImageSize,
    mask: Bool[np.ndarray, "t h w"] | None = None,
) -> tuple[UInt8[np.ndarray, "t h1 w1 3"], Bool[np.ndarray, "t h1 w1"] | None]:
    """Resize CPU data before caching without expanding RGB to float32."""
    target = validate_positive_int_size(cover)
    size = (target.height, target.width)
    if frames.shape[1:3] == size:
        return frames, mask

    # A stride-only permutation keeps OpenCV's channels-last storage.
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
    resized = torch.nn.functional.interpolate(
        pixels, size=size, mode="bilinear", align_corners=False, antialias=True
    )
    rgb = resized.permute(0, 2, 3, 1).numpy()
    if mask is None:
        return rgb, None
    binary = torch.from_numpy(mask.view(np.uint8)).unsqueeze(1)
    labels = torch.nn.functional.interpolate(
        binary, size=size, mode="nearest-exact"
    )
    return rgb, labels[:, 0].numpy().view(np.bool_)


@jaxtyped(typechecker=beartype)
def resize_cover_arrays(
    image: UInt8[np.ndarray, "h w 3"],
    cover: ImageSize,
    mask: Bool[np.ndarray, "h w"] | None = None,
) -> tuple[UInt8[np.ndarray, "h1 w1 3"], Bool[np.ndarray, "h1 w1"] | None]:
    """Apply the same deterministic preprocessing as a single-frame clip."""
    frames, masks = resize_uint8_batch(
        image[None], cover, None if mask is None else mask[None]
    )
    return frames[0], None if masks is None else masks[0]
