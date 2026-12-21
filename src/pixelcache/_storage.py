"""Image storage, format conversions and read-only views."""

import io
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, UInt8
from klogr.path import path_basename, path_stat
from PIL import Image

from pixelcache.tools.cache import jaxtyped
from pixelcache.tools.image import (
    ImageSize,
    numpy2tensor,
    pil2tensor,
    read_image,
    tensor2numpy,
    tensor2pil,
)

VALID_IMAGES = Literal["pil", "numpy", "torch"]


# PIL modes pixelcache stores natively: RGB (3-channel uint8), L
# (grayscale uint8), 1 (binary). Anything else (RGBA, P, CMYK, YCbCr,
# LAB, etc.) is normalized to one of these on construction.
_PIL_NATIVE_MODES = frozenset({"RGB", "L", "1"})


def _path_fingerprint(path: str) -> tuple[int, int] | None:
    """Return `(mtime_ns, size)` for `path`, or `None` if it doesn't exist.

    Used by `HashableImage.get_filename()` to detect when a path
    constructed from a local file has been overwritten since
    construction. If the fingerprint changed, the cached path no
    longer represents this HashableImage's pixels and we must
    materialize a fresh temp file from `self._image` instead.
    """
    try:
        st = path_stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _normalize_pil_mode(img: Image.Image) -> Image.Image:
    """Convert PIL images outside the supported mode set to RGB.

    Pixelcache's `dtype()` claims a `Literal["L", "RGB", "1"]` return
    type — beartype/jaxtyping enforce that at runtime. PIL inputs in
    other modes (RGBA from transparent PNGs, P from palette images,
    etc.) violate the contract and crash downstream `hash()` / `eq` /
    `dtype()` calls. Normalize on the way in so the contract holds.

    RGBA → RGB drops alpha (the most common case — transparent PNGs);
    callers needing alpha should handle it explicitly before passing
    in.
    """
    if img.mode in _PIL_NATIVE_MODES:
        return img
    return img.convert("RGB")


class ImageStorage:
    """Own image data and provide conversions between supported formats."""

    _image: torch.Tensor | np.ndarray | Image.Image

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        image: (
            str
            | Path
            | bytes
            | Image.Image
            | UInt8[np.ndarray, "h w 3"]
            | UInt8[np.ndarray, "h w"]
            | Bool[np.ndarray, "h w"]
            | Float[torch.Tensor, "1 c h w"]
            | Bool[torch.Tensor, "1 1 h w"]
        ),
    ) -> None:
        """Initialize a HashableImage from a path, URL, bytes, PIL, numpy, or tensor.

        Instances are immutable: `_image` is set only here and never mutated.
        Construction does not touch disk; a temp file is materialized lazily
        on the first `get_filename()` call.

        Args:
            image: Source data. `str` / `Path` is loaded via `read_image`
                (file path or HTTP URL). `bytes` is decoded as image data.
                `Image.Image`, `np.ndarray`, and `torch.Tensor` are stored
                in-memory without writing to disk.

        """
        # Deep-copy mutable inputs so external mutation of the source
        # can't silently invalidate the cached hash. `read_image` and
        # `Image.open` already return fresh objects, so they don't
        # need an extra copy.
        if isinstance(image, torch.Tensor):
            self._image = image.detach().cpu().clone()
        elif isinstance(image, str | Path):
            try:
                self._image = read_image(image)
            except Exception as e:
                msg = f"Error reading image {image}: {e}"
                raise RuntimeError(msg) from e
        elif isinstance(image, Image.Image):
            self._image = _normalize_pil_mode(image).copy()
        elif isinstance(image, bytes):
            # `Image.open` on BytesIO is lazy — the PIL object keeps a
            # reference to the buffer. `.copy()` materializes the pixel
            # data eagerly so the buffer can be GC'd and no later
            # mutation of `image` (if it were aliased somewhere) can
            # corrupt the cached hash.
            self._image = _normalize_pil_mode(
                Image.open(io.BytesIO(image)),
            ).copy()
        elif isinstance(image, np.ndarray):
            self._image = image.copy()
        else:
            self._image = image

        # Source string: a real path/URL if we were constructed from one,
        # otherwise None until get_filename() materializes a temp file.
        self._image_str: str | None = (
            str(image) if isinstance(image, str | Path) else None
        )
        # Source fingerprint at construction time (mtime_ns, size).
        # Used by `get_filename` to detect "source file changed under us"
        # and re-materialize a temp from `self._image` instead of
        # handing back a stale path that no longer matches our pixels.
        # Only meaningful for local-file construction.
        self._src_fingerprint: tuple[int, int] | None = (
            _path_fingerprint(self._image_str)
            if self._image_str is not None
            and not self._image_str.startswith(("http://", "https://"))
            else None
        )
        # Lazy content-fingerprint cache for __hash__. Safe because _image
        # is set only in __init__ and never mutated.
        self._cached_hash: int | None = None

    @staticmethod
    def decode_bytes(
        data: bytes,
        *,
        unchanged: bool = False,
    ) -> UInt8[np.ndarray, "h w 3"] | UInt8[np.ndarray, "h w"]:
        """Decode image bytes to a uint8 numpy array without temp-file I/O.

        For high-throughput use cases (e.g. sensor frame loops)
        where raw JPEG/PNG bytes need efficient decoding without
        creating a HashableImage instance or temp files.

        Args:
            data: Raw image bytes (JPEG, PNG, etc.).
            unchanged: If True, preserve original channel layout
                (single-channel grayscale shape `h w`). If False,
                decode as BGR then convert to RGB → shape `h w 3`.

        Returns:
            Decoded image as a `uint8` numpy array — `h w 3` for RGB,
            `h w` for grayscale (`unchanged=True`).

        Raises:
            ValueError: If decoding fails.

        """
        buf = np.frombuffer(data, dtype=np.uint8)
        flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
        img = cv2.imdecode(buf, flag)
        if img is None:
            msg = "Failed to decode image bytes"
            raise ValueError(msg)
        if not unchanged and img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    @property
    def _mode(self) -> VALID_IMAGES:
        if isinstance(self._image, torch.Tensor):
            return "torch"
        if isinstance(self._image, np.ndarray):
            return "numpy"
        if isinstance(self._image, Image.Image):
            return "pil"
        msg = "Invalid image type"
        raise ValueError(msg)

    @jaxtyped(typechecker=beartype)
    def size(self) -> ImageSize:
        """Calculate the size of the HashableImage object.

        This method calculates and returns the size of the HashableImage
            object
        as an ImageSize object. The size is determined based on the
            dimensions
        of the image stored in the HashableImage object.

        Args:
            self (HashableImage): The HashableImage object for which the
                size needs to be determined.

        Returns:
            ImageSize: An ImageSize object representing the size (width and
                height) of the HashableImage object.

        """
        return ImageSize.from_image(self._image)

    @jaxtyped(typechecker=beartype)
    def mean(self) -> float:
        """Calculate the mean value of the image data stored in the.

            HashableImage object.

        This method does not accept any arguments.

        Returns:
            float: The mean value of the image data, rounded to two decimal
                places.

        """
        if isinstance(self._image, torch.Tensor):
            value = self._image.float().mean().item()
        else:
            value = np.mean(np.asarray(self._image))
        # two decimal places
        return round(value, 5)

    @jaxtyped(typechecker=beartype)
    def std(self) -> float:
        """Calculate the standard deviation of the image data.

        This method operates on the image data stored in the HashableImage
            object.

        Returns:
            float: The standard deviation of the image data, rounded to two
                decimal places.

        """
        if isinstance(self._image, torch.Tensor):
            value = self._image.float().std().item()
        else:
            value = np.std(np.asarray(self._image))
        return round(value, 5)

    @jaxtyped(typechecker=beartype)
    def min(self) -> float:
        """Calculate and return the minimum value in the HashableImage object.

        This method analyzes the HashableImage object and returns the
            smallest value found within it. The returned value is rounded to
            two decimal places for precision.

        Args:
            None
        Returns:
            float: The minimum value in the HashableImage object, rounded to
                2 decimal places.

        """
        if isinstance(self._image, torch.Tensor):
            value = self._image.float().min().item()
        else:
            value = float(np.min(np.asarray(self._image)))
        return round(value, 5)

    @jaxtyped(typechecker=beartype)
    def max(self) -> float:
        """Calculate and return the maximum value in the HashableImage object.

        This method does not require any arguments. It traverses through the
            HashableImage object,
        finds the maximum value, and then rounds it to two decimal places
            before returning.

        Returns:
            float: The maximum value in the HashableImage object, rounded to
                two decimal places.

        """
        if isinstance(self._image, torch.Tensor):
            value = self._image.float().max().item()
        else:
            value = float(np.max(np.asarray(self._image)))
        return round(value, 5)

    @jaxtyped(typechecker=beartype)
    def sum(self) -> float:
        """Calculate the sum of all elements in the HashableImage object.

        This method iterates over all elements in the HashableImage object
            and sums them up.

        Args:
            None
        Returns:
            float: The sum of all elements in the HashableImage object. The
                sum is rounded to two decimal places for precision.

        """
        if isinstance(self._image, torch.Tensor):
            value = self._image.float().sum().item()
        else:
            value = float(np.sum(np.asarray(self._image)))
        return round(value, 5)

    @jaxtyped(typechecker=beartype)
    def dtype(self) -> Literal["L", "RGB", "1"]:
        """Get the dtype of the image.

        This method returns the dtype of the image based on the mode of the
            image.

        Returns:
            str: The dtype of the image.

        """
        if isinstance(self._image, Image.Image):
            mode = self._image.mode
            if mode in _PIL_NATIVE_MODES:
                return cast("Literal['L', 'RGB', '1']", mode)
            msg = f"Invalid PIL mode {mode}"
            raise ValueError(msg)
        if isinstance(self._image, np.ndarray):
            if self._image.ndim == 2 and self._image.dtype == np.uint8:
                return "L"
            if self._image.ndim == 3 and self._image.dtype == np.uint8:
                return "RGB"
            if self._image.ndim == 2 and self._image.dtype == bool:
                return "1"
            msg = "Invalid numpy image type"
            raise ValueError(msg)
        if isinstance(self._image, torch.Tensor):
            if self._image.size(1) == 3 or (
                self._image.size(1) == 1 and self._image.dtype == torch.float32
            ):
                return "RGB"
            if self._image.size(1) == 1 and self._image.dtype == torch.bool:
                return "1"
            msg = "Invalid torch image type"
            raise ValueError(msg)
        msg = "Unsupported image type"
        raise TypeError(msg)

    def __repr__(self) -> str:
        """Return a cheap repr — mode, dtype, size, source basename.

        Does NOT call `mean/std/min/max` or `get_filename()` (which
        previously made `repr()` an O(image) operation that hit disk
        for in-memory images). For the verbose form including
        statistics, call `summary()` explicitly.
        """
        src = (
            path_basename(self._image_str)
            if self._image_str is not None
            else "mem"
        )
        return (
            f"HashableImage(mode={self._mode}, dtype={self.dtype()}, "
            f"size={self.size()}, src={src})"
        )

    @jaxtyped(typechecker=beartype)
    def pil(self) -> Image.Image:
        """Return image data as a PIL Image (independent copy).

        Always returns a fresh image — callers can safely mutate it
        without affecting the HashableImage's internal state. For
        zero-copy access when you promise not to mutate, use
        `pil_view()`.
        """
        if isinstance(self._image, torch.Tensor):
            return tensor2pil(self._image)
        if isinstance(self._image, np.ndarray):
            return Image.fromarray(self._image)
        return self._image.copy()

    @jaxtyped(typechecker=beartype)
    def pil_view(self) -> Image.Image:
        """Return image data as a PIL Image, **no copy** in PIL mode.

        Zero-copy alternative to `pil()` for read-only consumers in
        perf-critical loops. **Mutating the returned image mutates the
        HashableImage's internal state and silently invalidates the
        cached hash** — only use when you control the buffer lifetime.
        """
        if isinstance(self._image, torch.Tensor):
            return tensor2pil(self._image)
        if isinstance(self._image, np.ndarray):
            return Image.fromarray(self._image)
        return self._image

    @jaxtyped(typechecker=beartype)
    def numpy(
        self,
    ) -> (
        UInt8[np.ndarray, "h w 3"]
        | UInt8[np.ndarray, "h w"]
        | Bool[np.ndarray, "h w 3"]
        | Bool[np.ndarray, "h w"]
    ):
        """Return image data as a NumPy array (independent copy).

        Always returns a fresh array — callers can safely mutate it
        without affecting the HashableImage's internal state. For
        zero-copy access when you promise not to mutate, use
        `numpy_view()`.

        Returns:
            Independent `np.ndarray` with shape `h w 3` / `h w` and
            dtype `uint8` (or `bool` for binary images).

        """
        if isinstance(self._image, torch.Tensor):
            return tensor2numpy(
                self._image,
                output_type=(
                    bool if self._image.dtype == torch.bool else np.uint8
                ),
            )
        if isinstance(self._image, np.ndarray):
            return self._image.copy()
        return np.array(self._image)

    @jaxtyped(typechecker=beartype)
    def numpy_view(
        self,
    ) -> (
        UInt8[np.ndarray, "h w 3"]
        | UInt8[np.ndarray, "h w"]
        | Bool[np.ndarray, "h w 3"]
        | Bool[np.ndarray, "h w"]
    ):
        """Return image data as a read-only NumPy view (no copy in numpy mode).

        Zero-copy alternative to `numpy()` for read-only consumers in
        perf-critical loops. The returned array is marked
        `writeable=False`: accidental mutation raises `ValueError`
        instead of silently invalidating the cached hash.

        For torch and PIL modes the conversion path inherently
        allocates a new array, but the same read-only flag is applied
        for API consistency.
        """
        if isinstance(self._image, torch.Tensor):
            arr = tensor2numpy(
                self._image,
                output_type=(
                    bool if self._image.dtype == torch.bool else np.uint8
                ),
            )
        elif isinstance(self._image, np.ndarray):
            arr = self._image.view()
        else:
            arr = np.asarray(self._image)
        arr.setflags(write=False)
        return arr

    @jaxtyped(typechecker=beartype)
    def tensor(
        self,
    ) -> Float[torch.Tensor, "1 c h w"] | Bool[torch.Tensor, "1 c h w"]:
        """Return image data as a `1 c h w` tensor (independent copy).

        Always returns a fresh tensor — callers can safely mutate it
        (in-place ops, masked assignment, etc.) without affecting the
        HashableImage's internal state. For zero-copy access when you
        promise not to mutate, use `tensor_view()`.
        """
        if isinstance(self._image, torch.Tensor):
            return self._image.clone()
        if isinstance(self._image, np.ndarray):
            return numpy2tensor(self._image)
        return pil2tensor(self._image)

    @jaxtyped(typechecker=beartype)
    def tensor_view(
        self,
    ) -> Float[torch.Tensor, "1 c h w"] | Bool[torch.Tensor, "1 c h w"]:
        """Return image data as a `1 c h w` tensor, **no copy** in torch mode.

        Zero-copy alternative to `tensor()` for read-only consumers in
        perf-critical loops. **Mutating the returned tensor mutates the
        HashableImage's internal state and silently invalidates the
        cached hash** — only use when you control the buffer lifetime.
        """
        if isinstance(self._image, torch.Tensor):
            return self._image
        if isinstance(self._image, np.ndarray):
            return numpy2tensor(self._image)
        return pil2tensor(self._image)

    def bytes(self) -> bytes:
        """Convert the image data to a bytes object.

        This method converts the image data stored in the HashableImage
            object into a bytes object.

        Returns:
            bytes: The image data as a bytes object.

        """
        pil_image = self.pil()
        # BytesIO is a file-like buffer stored in memory
        img_bytes = io.BytesIO()
        # image.save expects a file-like as a argument
        pil_image.save(img_bytes, format="PNG")
        # Turn the BytesIO object back into a bytes object
        return img_bytes.getvalue()

    @property
    @jaxtyped(typechecker=beartype)
    def mode(self) -> Literal["pil", "numpy", "torch"]:
        """Retrieve the mode of the HashableImage object.

        This method returns the mode of the HashableImage object. The mode
            can be one of three values: 'pil', 'numpy', or 'torch', each
            representing a different image format.

        Args:
            None
        Returns:
            str: The mode of the HashableImage object. This is a string
                indicating whether the image is in 'pil', 'numpy', or
                'torch' format.

        """
        return self._mode

    @jaxtyped(typechecker=beartype)
    def is_binary(self) -> bool:
        """Check if the image data in the HashableImage object is binary.

        This method evaluates whether the image data contained within the
        HashableImage object is binary or not.

        Args:
            self (HashableImage): The HashableImage object containing image
                data.

        Returns:
            bool: Returns True if the image data is binary, False otherwise.

        """
        if isinstance(self._image, torch.Tensor):
            return self._image.dtype == torch.bool
        if isinstance(self._image, np.ndarray):
            return self._image.dtype == bool
        if isinstance(self._image, Image.Image):
            return self._image.mode == "1"
        msg = "Invalid image mode"
        raise ValueError(msg)

    @jaxtyped(typechecker=beartype)
    def is_rgb(self) -> bool:
        """Return True if this image has 3 RGB channels.

        Each backend exposes channel count differently:
        - torch: `(1, c, h, w)` → `shape[1] == 3`.
        - numpy: `(h, w, c)` for 3-channel, `(h, w)` for 1-channel.
        - PIL: no `.shape`; check `Image.mode == "RGB"`.
        """
        if isinstance(self._image, torch.Tensor):
            return self._image.shape[1] == 3
        if isinstance(self._image, Image.Image):
            return self._image.mode == "RGB"
        return len(self._image.shape) == 3 and self._image.shape[2] == 3

    @property
    def shape(self) -> tuple[int, int] | tuple[int, int, int]:
        """Return the shape of the HashableImage object.

        This method determines and returns the shape of the HashableImage
            object. For binary images, the shape is a tuple of two integers
            representing height and width. For RGB images, the shape is a
            tuple of three integers representing height, width, and
            channels.

        Args:
            self (HashableImage): The HashableImage object for which the
                shape needs to be determined.

        Returns:
            Tuple[int, int]: If the image is binary, returns a tuple
                representing (height, width).
            Tuple[int, int, int]: If the image is RGB, returns a tuple
                representing (height, width, 3).

        Raises:
            ValueError: If the image is neither binary nor RGB.

        """
        h = int(self.size().height)
        w = int(self.size().width)
        if self.is_rgb():
            return (h, w, 3)
        # Binary ("1") and grayscale ("L") are both single-channel —
        # dtype() distinguishes them where needed.
        return (h, w)

    @jaxtyped(typechecker=beartype)
    def raw(
        self,
    ) -> (
        Image.Image
        | UInt8[np.ndarray, "h w 3"]
        | UInt8[np.ndarray, "h w"]
        | Bool[np.ndarray, "h w"]
        | Float[torch.Tensor, "1 c h w"]
        | Bool[torch.Tensor, "1 1 h w"]
    ):
        """Return the underlying image as its native type (independent copy).

        For callers who don't know or care about the storage mode,
        this returns whatever native type the image was stored as
        (PIL.Image, np.ndarray, or torch.Tensor) — but always a
        fresh, mutation-safe copy. For zero-copy access use
        `raw_view()`.
        """
        if isinstance(self._image, torch.Tensor):
            return self._image.clone()
        if isinstance(self._image, np.ndarray):
            return self._image.copy()
        return self._image.copy()

    @jaxtyped(typechecker=beartype)
    def raw_view(
        self,
    ) -> (
        Image.Image
        | UInt8[np.ndarray, "h w 3"]
        | UInt8[np.ndarray, "h w"]
        | Bool[np.ndarray, "h w"]
        | Float[torch.Tensor, "1 c h w"]
        | Bool[torch.Tensor, "1 1 h w"]
    ):
        """Return the underlying image as its native type, **no copy**.

        Zero-copy alternative to `raw()` for read-only consumers in
        perf-critical loops. **Mutating the returned object mutates
        the HashableImage's internal state and silently invalidates
        the cached hash** — only use when you control the buffer
        lifetime.
        """
        return self._image
