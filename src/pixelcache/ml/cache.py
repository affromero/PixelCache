"""Persistent atomic on-disk cache for deterministically resized samples."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from beartype import beartype
from jaxtyping import Bool, UInt8, jaxtyped
from klogr.path import path_exists, path_mkdir, path_open, path_remove
from numpy.lib.npyio import NpzFile
from pydantic import BaseModel, ConfigDict

from pixelcache.ml.io import IMAGE_INTERPOLATION, MASK_INTERPOLATION

CACHE_FORMAT_VERSION = 1


class CacheCorruptionError(ValueError):
    """Raised when a cached `.npz` entry is corrupt or fails validation."""


class CacheKey(BaseModel):
    """Immutable content-addressed key for a preprocessed cache entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = CACHE_FORMAT_VERSION
    image_digest: str
    mask_digest: str | None = None
    target_height: int
    target_width: int
    cover_height: int
    cover_width: int
    interpolation: str = IMAGE_INTERPOLATION
    mask_interpolation: str = MASK_INTERPOLATION

    def digest(self) -> str:
        """Return a stable 64-character SHA-256 hex digest for this key.

        Returns:
            Lowercase 64-character hexadecimal SHA-256 key digest.

        """
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@jaxtyped(typechecker=beartype)
def save_archive(
    target: Path,
    pixels: UInt8[np.ndarray, "*dims 3"],
    mask: Bool[np.ndarray, "*dims"] | None,
    indices: tuple[int, ...] | None = None,
) -> Path:
    """Publish a complete image or clip atomically across loader workers."""
    with tempfile.NamedTemporaryFile(
        dir=target.parent,
        prefix=f".{target.stem[:16]}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp = Path(handle.name)
        try:
            has_mask = np.array(mask is not None, dtype=np.bool_)
            if indices is None:
                if mask is None:
                    np.savez(handle, image=pixels, has_mask=has_mask)
                else:
                    np.savez(
                        handle, image=pixels, has_mask=has_mask, mask=mask
                    )
            else:
                frames = np.asarray(indices, dtype=np.int64)
                if mask is None:
                    np.savez(
                        handle,
                        video=pixels,
                        has_mask=has_mask,
                        frame_indices=frames,
                    )
                else:
                    np.savez(
                        handle,
                        video=pixels,
                        has_mask=has_mask,
                        frame_indices=frames,
                        mask=mask,
                    )
            handle.close()
            temp.replace(target)
        except BaseException:
            path_remove(str(temp), non_exist_ok=True)
            raise
    return target


@jaxtyped(typechecker=beartype)
def _extract_archive_arrays(
    loaded: object,
    key: CacheKey,
    target_path: Path,
) -> tuple[UInt8[np.ndarray, "h w 3"], Bool[np.ndarray, "h w"] | None]:
    """Validate and copy arrays out of a loaded `.npz` archive.

    Args:
        loaded: Object returned by `numpy.load(..., allow_pickle=False)`.
        key: Expected `CacheKey` defining shapes and mask presence.
        target_path: Cache file path for error reporting.

    Returns:
        Validated contiguous `(image_u8, mask_bool_or_none)` arrays.

    Raises:
        CacheCorruptionError: If `loaded` is not an `NpzFile` or fails key,
            dtype, or shape validation.

    """
    if not isinstance(loaded, NpzFile):
        msg = f"Cache file is not an npz archive: {target_path}"
        raise CacheCorruptionError(msg)

    expected_has_mask = key.mask_digest is not None
    expected_image_shape = (key.cover_height, key.cover_width, 3)
    expected_mask_shape = (key.cover_height, key.cover_width)

    with loaded as archive:
        if "image" not in archive or "has_mask" not in archive:
            msg = f"Cache archive missing required arrays: {target_path}"
            raise CacheCorruptionError(msg)
        has_mask_arr = archive["has_mask"]
        if has_mask_arr.dtype != np.bool_ or has_mask_arr.shape != ():
            msg = f"Invalid has_mask metadata in cache archive: {target_path}"
            raise CacheCorruptionError(msg)
        has_mask = bool(has_mask_arr.item())
        if has_mask != expected_has_mask:
            msg = (
                "Cache archive has_mask mismatch: "
                f"expected {expected_has_mask}, got {has_mask} "
                f"in {target_path}"
            )
            raise CacheCorruptionError(msg)

        image_arr = archive["image"]
        if (
            image_arr.dtype != np.uint8
            or image_arr.shape != expected_image_shape
        ):
            msg = (
                f"Invalid image array in cache archive {target_path}: "
                f"expected uint8 {expected_image_shape}, got "
                f"{image_arr.dtype} {image_arr.shape}"
            )
            raise CacheCorruptionError(msg)
        image_out = np.ascontiguousarray(image_arr, dtype=np.uint8)

        mask_out: Bool[np.ndarray, "h w"] | None = None
        if expected_has_mask:
            if "mask" not in archive:
                msg = f"Cache archive missing mask array: {target_path}"
                raise CacheCorruptionError(msg)
            mask_arr = archive["mask"]
            if (
                mask_arr.dtype != np.bool_
                or mask_arr.shape != expected_mask_shape
            ):
                msg = (
                    f"Invalid mask array in cache archive {target_path}: "
                    f"expected bool {expected_mask_shape}, got "
                    f"{mask_arr.dtype} {mask_arr.shape}"
                )
                raise CacheCorruptionError(msg)
            mask_out = np.ascontiguousarray(mask_arr, dtype=np.bool_)
        elif "mask" in archive:
            msg = f"Unexpected mask array in cache archive: {target_path}"
            raise CacheCorruptionError(msg)

    return image_out, mask_out


class PreprocessedCache:
    """Atomic `.npz` cache for deterministically resized image and mask pairs.

    Entries are stored as single `.npz` files containing calibrated `uint8` RGB
    images and optional `bool` masks, loaded strictly with `allow_pickle=False`
    and validated against expected shapes and dtypes. No in-memory cache is
    retained across reads.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        version: int = CACHE_FORMAT_VERSION,
    ) -> None:
        """Initialize the cache directory.

        Args:
            cache_dir: Directory where `.npz` cache files are stored.
            version: Cache schema version included in every entry key.

        Raises:
            ValueError: If `version` is not a positive integer.

        """
        if isinstance(version, bool) or version <= 0:
            msg = f"cache version must be a positive integer, got {version}"
            raise ValueError(msg)
        self._cache_dir = Path(cache_dir)
        self._version = version
        path_mkdir(self._cache_dir, parents=True, exist_ok=True)

    @property
    def cache_dir(self) -> Path:
        """Return the root directory storing cached `.npz` entries."""
        return self._cache_dir

    @property
    def version(self) -> int:
        """Return the active cache format version."""
        return self._version

    def entry_path(self, key: CacheKey) -> Path:
        """Compute the on-disk `.npz` path for `key`.

        Args:
            key: Content-addressed `CacheKey`.

        Returns:
            Path to the `.npz` file inside `cache_dir`.

        """
        return self._cache_dir / f"{key.digest()}.npz"

    @jaxtyped(typechecker=beartype)
    def load(
        self,
        key: CacheKey,
    ) -> (
        tuple[
            UInt8[np.ndarray, "h w 3"],
            Bool[np.ndarray, "h w"] | None,
        ]
        | None
    ):
        """Load and validate a cached entry if present on disk.

        Args:
            key: Content-addressed `CacheKey`.

        Returns:
            Tuple `(image_u8, mask_bool_or_none)` on cache hit, or `None` on
            cache miss.

        Raises:
            CacheCorruptionError: If the cache file exists but is unreadable,
                requires pickle, or fails key, shape, or dtype validation.

        """
        target_path = self.entry_path(key)
        target_str = str(target_path)
        if not path_exists(target_str):
            return None

        try:
            with path_open(target_str, "rb") as handle:
                loaded = np.load(handle, allow_pickle=False)
                result = _extract_archive_arrays(loaded, key, target_path)
        except CacheCorruptionError:
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
            KeyError,
        ) as exc:
            msg = f"Failed to load cache archive {target_path}: {exc}"
            raise CacheCorruptionError(msg) from exc
        return result

    @jaxtyped(typechecker=beartype)
    def save(
        self,
        key: CacheKey,
        image: UInt8[np.ndarray, "h w 3"],
        mask: Bool[np.ndarray, "h w"] | None = None,
    ) -> Path:
        """Atomically persist a resized image and optional mask to disk.

        Writes to a unique temporary file in `cache_dir` and replaces the
        target path atomically.

        Args:
            key: Content-addressed `CacheKey`.
            image: Calibrated `(H, W, 3)` `uint8` RGB array matching `key`.
            mask: Optional `(H, W)` boolean mask matching `key`.

        Returns:
            Path to the committed `.npz` cache file.

        Raises:
            ValueError: If `image` or `mask` shapes or presence disagree with
                `key`.

        """
        expected_image_shape = (key.cover_height, key.cover_width, 3)
        if image.shape != expected_image_shape:
            msg = (
                f"image shape {image.shape} does not match key cover shape "
                f"{expected_image_shape}"
            )
            raise ValueError(msg)
        expected_has_mask = key.mask_digest is not None
        if expected_has_mask != (mask is not None):
            msg = (
                f"mask presence ({mask is not None}) does not match key "
                f"({expected_has_mask})"
            )
            raise ValueError(msg)
        if mask is not None and mask.shape != (
            key.cover_height,
            key.cover_width,
        ):
            msg = (
                f"mask shape {mask.shape} does not match key cover shape "
                f"{(key.cover_height, key.cover_width)}"
            )
            raise ValueError(msg)

        return save_archive(self.entry_path(key), image, mask)
