"""Aspect-ratio bucketing and spatial geometry helpers for ML preprocessing."""

import math
from collections.abc import Sequence

from pixelcache.tools.image import ImageSize


def validate_positive_int_size(size: ImageSize) -> ImageSize:
    """Validate that an `ImageSize` uses positive integer pixel dimensions.

    Args:
        size: Image dimensions to validate.

    Returns:
        The validated `ImageSize` instance.

    Raises:
        ValueError: If `size` is normalized or has non-positive or non-integer
            dimensions.

    """
    if size.is_normalized:
        msg = f"Expected integer pixel ImageSize, got normalized: {size}"
        raise ValueError(msg)
    if (
        isinstance(size.height, bool)
        or isinstance(size.width, bool)
        or not isinstance(size.height, int)
        or not isinstance(size.width, int)
    ):
        msg = f"Expected integer ImageSize dimensions, got: {size}"
        raise TypeError(msg)
    if size.height <= 0 or size.width <= 0:
        msg = f"Expected positive ImageSize dimensions, got: {size}"
        raise ValueError(msg)
    return size


def compute_cover_size(source: ImageSize, target: ImageSize) -> ImageSize:
    """Compute minimal integer cover dimensions preserving aspect ratio.

    Scales `source` by `max(target.height / source.height,
    target.width / source.width)` using exact integer ceiling arithmetic so the
    resulting dimensions always cover `target` without floating-point
    undershoot or overshoot.

    Args:
        source: Source image dimensions in pixels.
        target: Target crop dimensions in pixels.

    Returns:
        Cover `ImageSize` with `height >= target.height` and
        `width >= target.width`.

    """
    src = validate_positive_int_size(source)
    dst = validate_positive_int_size(target)
    if dst.height * src.width >= dst.width * src.height:
        cover_height = dst.height
        cover_width = max(
            dst.width,
            (src.width * dst.height + src.height - 1) // src.height,
        )
    else:
        cover_width = dst.width
        cover_height = max(
            dst.height,
            (src.height * dst.width + src.width - 1) // src.width,
        )
    return ImageSize(height=cover_height, width=cover_width)


def compute_center_crop_offset(
    resized: ImageSize,
    target: ImageSize,
) -> tuple[int, int]:
    """Compute `(top, left)` pixel offsets for a center crop.

    Args:
        resized: Dimensions of the resized image covering `target`.
        target: Desired output crop dimensions.

    Returns:
        Tuple of `(top, left)` non-negative pixel offsets.

    Raises:
        ValueError: If sizes are invalid or `resized` is smaller than `target`.

    """
    src = validate_positive_int_size(resized)
    dst = validate_positive_int_size(target)
    if src.height < dst.height or src.width < dst.width:
        msg = f"Resized size {src} must be at least as large as target {dst}"
        raise ValueError(msg)
    top = (src.height - dst.height) // 2
    left = (src.width - dst.width) // 2
    return top, left


def choose_bucket(size: ImageSize, buckets: Sequence[ImageSize]) -> int:
    """Select the bucket index with the nearest log aspect ratio.

    Ties are broken stably by returning the first matching bucket index.

    Args:
        size: Source image dimensions in pixels.
        buckets: Non-empty sequence of candidate bucket dimensions.

    Returns:
        Zero-based index of the closest bucket in `buckets`.

    Raises:
        ValueError: If `buckets` is empty or any size is not a positive
            integer `ImageSize`.

    """
    src = validate_positive_int_size(size)
    if not buckets:
        msg = "buckets must be non-empty"
        raise ValueError(msg)
    src_log_ratio = math.log(src.width / src.height)
    best_index = 0
    best_distance = math.inf
    for idx, bucket in enumerate(buckets):
        validated = validate_positive_int_size(bucket)
        distance = abs(
            src_log_ratio - math.log(validated.width / validated.height)
        )
        if distance < best_distance:
            best_distance = distance
            best_index = idx
    return best_index
