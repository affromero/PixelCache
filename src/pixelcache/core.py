import base64
import tempfile
from numbers import Number
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import xxhash
from beartype import beartype
from jaxtyping import Float, UInt8
from klogr import get_logger
from matplotlib import colormaps
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from pixelcache._collections import HashableDict, HashableList
from pixelcache._storage import ImageStorage, _path_fingerprint
from pixelcache._types import BoundingBox, Points
from pixelcache.data.palette import color_palette
from pixelcache.tools.bbox import crop_from_bbox, uncrop_from_bbox
from pixelcache.tools.cache import jaxtyped
from pixelcache.tools.cache import pseudo_hash as _pseudo_hash
from pixelcache.tools.image import (
    ImageSize,
    center_pad,
    make_image_grid,
    save_image,
    to_binary,
)
from pixelcache.tools.mask import (
    crop_from_mask,
    mask2bbox,
    mask2squaremask,
    mask_blend,
    morphology_ex,
    remove_small_regions,
)
from pixelcache.tools.text import create_text

PALETTE_DEFAULT = color_palette()

logger = get_logger()
pseudo_hash = _pseudo_hash


class HashableImage(ImageStorage):
    """Hashable image class."""

    def _create_tmp_file(self) -> str:
        """Materialize this image to a fresh temp PNG and cache the path.

        Updates both `_image_str` and `_src_fingerprint` so subsequent
        `get_filename()` calls hit the cached path instead of writing
        a new temp every time. Without the fingerprint refresh, an
        in-memory HashableImage (whose `_src_fingerprint` starts at
        `None`) would leak a new file on every call.
        """
        self._image_str = tempfile.NamedTemporaryFile(
            prefix="pixelcache_", suffix=".png", delete=False
        ).name
        self.save(self._image_str)
        self._src_fingerprint = _path_fingerprint(self._image_str)
        return self._image_str

    @staticmethod
    def from_base64(base64_str: str) -> "HashableImage":
        """Create a HashableImage from a base64 string."""
        return HashableImage(base64.b64decode(base64_str))

    def get_filename(self) -> str:
        """Return a local filename whose bytes match this image's pixels.

        Returns the source path if the HashableImage was constructed
        from one AND that path still has the same `(mtime_ns, size)`
        fingerprint we captured at construction. If the source file
        was overwritten, deleted, or replaced under us — or if
        construction was from an in-memory source / URL / temp that's
        since been GC'd — materialize a fresh temp file from
        `self._image` and cache its path.

        This is the v0.1.0 fidelity contract: the path we return is
        guaranteed to decode to the same image we hold in memory.
        """
        if (
            self._image_str is not None
            and self._src_fingerprint is not None
            and _path_fingerprint(self._image_str) == self._src_fingerprint
        ):
            return self._image_str
        # Either we were constructed from a non-path source, or the
        # path has changed under us. Materialize a fresh temp.
        return self._create_tmp_file()

    def get_local_filename(self) -> str:
        """Retrieve the local filename of the HashableImage object."""
        _filename = self.get_filename()
        if _filename.startswith("http"):
            return self._create_tmp_file()
        return _filename

    def set_filename(self, filename: str) -> None:
        """Set the canonical local filename for this HashableImage.

        Used when an existing image was just written to a known path
        (e.g. by an inpainting pass) and we want subsequent
        `get_filename()` calls to return that path instead of
        re-materializing a new temp.

        Refreshes `_src_fingerprint` to match the new path so the next
        `get_filename()` recognises the file as authoritative and
        doesn't trigger the "source changed under us" temp-materialize
        branch.
        """
        self._image_str = filename
        self._src_fingerprint = _path_fingerprint(filename)

    def save(
        self,
        path: Path | str,
        transparency: Literal["white", "black"] | None = None,
    ) -> None:
        """Save the image to disk, optionally making white or black transparent."""
        if transparency is not None:
            image = self.to_rgb().pil()
            image_np = self.to_rgb().numpy()
            if transparency == "white":
                mask = (image_np != 255).all(axis=-1)
            elif transparency == "black":
                mask = (image_np != 0).all(axis=-1)
            else:
                msg = f"Invalid transparency: {transparency}"
                raise ValueError(msg)
            # convert to rgba
            image_rgba = Image.new("RGBA", image.size)
            image_rgba.paste(image, mask=Image.fromarray(mask))
            image_rgba.save(path)
        else:
            save_image(self._image, path=str(path), normalize=False)

    def show(self) -> None:
        """Display the image represented by the HashableImage object."""
        self.pil().show()

    def downsample(self, factor: int) -> "HashableImage":
        """Downsample the given image by a specified factor."""
        new_size = ImageSize(
            height=round(self.size().height // factor),
            width=round(self.size().width // factor),
        )
        return self.resize(new_size)

    @jaxtyped(typechecker=beartype)
    def resize(
        self,
        size: ImageSize,
        mode: Literal["bilinear", "lanczos", "nearest"] = "bilinear",
    ) -> "HashableImage":
        """Resize the image to a specified size using different interpolation."""
        if size == self.size():
            return self
        is_binary = self.is_binary()
        image = self.to_rgb().raw_view()
        height = int(size.height)
        width = int(size.width)
        if isinstance(image, torch.Tensor):
            _image = torch.nn.functional.interpolate(
                image,
                size=(height, width),
                mode="nearest-exact" if mode == "nearest" else mode,
                align_corners=False if mode == "bilinear" else None,
            )
        elif isinstance(image, Image.Image):
            if mode == "nearest":
                _mode = Image.Resampling.NEAREST
            elif mode == "bilinear":
                _mode = Image.Resampling.BILINEAR
            elif mode == "lanczos":
                _mode = Image.Resampling.LANCZOS
            else:
                msg = f"Invalid mode: {mode}"
                raise ValueError(msg)
            _image = image.resize((width, height), _mode)
        else:
            if mode == "nearest":
                _mode = cv2.INTER_NEAREST
            elif mode == "bilinear":
                _mode = cv2.INTER_LINEAR
            elif mode == "lanczos":
                _mode = cv2.INTER_LANCZOS4
            else:
                msg = f"Invalid mode: {mode}"
                raise ValueError(msg)
            _image = cv2.resize(
                image,
                (width, height),
                interpolation=_mode,
            )
        output = HashableImage(_image)
        if is_binary:
            output = output.to_binary()
        return output

    @jaxtyped(typechecker=beartype)
    def resize_min_size(
        self, min_size: int, modulo: int = 16
    ) -> "HashableImage":
        """Resize the image to a specified minimum size."""
        image_size = self.size()
        height = image_size.height
        width = image_size.width
        if height < width:
            new_h = min_size
            new_w = round(width * (new_h / height))
        else:
            new_w = min_size
            new_h = round(height * (new_w / width))
        new_h = new_h - (new_h % modulo)
        new_w = new_w - (new_w % modulo)
        return self.resize(ImageSize(height=new_h, width=new_w))

    def rotate(
        self,
        rotation: float,
        mode: TF.InterpolationMode = TF.InterpolationMode.BILINEAR,
        *,
        expand: bool = True,
    ) -> "HashableImage":
        """Rotate the image by a given angle."""
        image_pt = self.tensor()
        image_pt = TF.rotate(
            image_pt, rotation, interpolation=mode, expand=expand
        )
        return HashableImage(image_pt)

    @jaxtyped(typechecker=beartype)
    def to_gray(self) -> "HashableImage":
        """Convert the image to grayscale."""
        image = self.to_rgb().raw_view()
        if isinstance(image, torch.Tensor):
            if image.shape[1] == 3:
                return HashableImage(
                    image.mean(1, keepdim=True).float(),
                )
            return self
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                return HashableImage(
                    cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
                )
            return self
        return HashableImage(image.convert("L"))

    @jaxtyped(typechecker=beartype)
    def apply_palette(
        self, _palette: UInt8[np.ndarray, "256 3"] | str = PALETTE_DEFAULT, /
    ) -> "HashableImage":
        """Apply a color palette to the HashableImage object."""
        rgb = self.to_rgb().numpy_view()
        # All channels must encode the same palette index.
        if not np.all(rgb[:, :, 0] == rgb[:, :, 1]) or not np.all(
            rgb[:, :, 0] == rgb[:, :, 2]
        ):
            msg = "To apply a palette, the image must be grayscale."
            raise ValueError(msg)
        if isinstance(_palette, str):
            if _palette not in colormaps:
                msg = f"Invalid palette: {_palette}. Valid colormaps are: {list(colormaps.keys())}"
                raise ValueError(msg)
            colors = np.asarray(colormaps.get_cmap(_palette)(range(256)))
            palette = (colors[:, :3] * 255).astype(np.uint8)
        else:
            palette = _palette
        return HashableImage(palette[rgb[:, :, 0]])

    @jaxtyped(typechecker=beartype)
    def to_rgb(self) -> "HashableImage":
        """Convert an image to RGB format."""
        if isinstance(self._image, torch.Tensor):
            if self._image.shape[1] == 1:
                return HashableImage(self._image.repeat(1, 3, 1, 1).float())
            return self
        if isinstance(self._image, np.ndarray):
            if len(self._image.shape) == 2:
                if self._image.dtype == bool:
                    return HashableImage(
                        cv2.cvtColor(
                            (self._image * 255).astype(np.uint8),
                            cv2.COLOR_GRAY2RGB,
                        ),
                    )
                return HashableImage(
                    cv2.cvtColor(self._image, cv2.COLOR_GRAY2RGB),
                )
            return self
        return HashableImage(self._image.convert("RGB"))

    @jaxtyped(typechecker=beartype)
    def to_binary(
        self,
        threshold: float = 0.0,
        area_min: float = 0,
        connectivity: int = 8,
    ) -> "HashableImage":
        """Convert an image to binary format."""
        if self.is_binary():
            return self
        mask = to_binary(self.numpy(), threshold=threshold)
        if area_min > 0:
            mask = remove_small_regions(
                mask, area_min, mode="holes", connectivity=connectivity
            )[0]
            mask = remove_small_regions(
                mask, area_min, mode="islands", connectivity=connectivity
            )[0]
        return HashableImage(mask)

    @jaxtyped(typechecker=beartype)
    def unique_values(self) -> tuple[list[float], torch.Tensor, list[int]]:
        """Get the unique values in the image."""
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
            self.tensor().unique(
                return_counts=True, return_inverse=True, sorted=True
            )
        )
        _unique = output[0].tolist()
        _indices = output[1]
        _count = output[2].tolist()
        return _unique, _indices, _count

    @jaxtyped(typechecker=beartype)
    def invert_binary(self) -> "HashableImage":
        """Invert a binary image."""
        if isinstance(self._image, torch.Tensor):
            return HashableImage(~self.to_binary().tensor())
        return HashableImage(~self.to_binary().numpy())

    @jaxtyped(typechecker=beartype)
    def invert_rgb(self) -> "HashableImage":
        """Invert the RGB values of the HashableImage object."""
        if isinstance(self._image, torch.Tensor):
            return HashableImage(1 - self.tensor())
        return HashableImage(255 - self.numpy())

    @staticmethod
    @jaxtyped(typechecker=beartype)
    def zeros_from_size(size: ImageSize) -> "HashableImage":
        """Create a HashableImage object with all elements initialized to zero."""
        return HashableImage(
            torch.zeros((1, 3, int(size.height), int(size.width))),
        )

    @jaxtyped(typechecker=beartype)
    def zeros_like(self) -> "HashableImage":
        """Create a new HashableImage object with all elements set to zero."""
        if isinstance(self._image, torch.Tensor):
            return HashableImage(torch.zeros_like(self._image))
        if isinstance(self._image, np.ndarray):
            return HashableImage(np.zeros_like(self._image))
        return HashableImage(
            Image.new(self._image.mode, self._image.size, 0),
        )

    @jaxtyped(typechecker=beartype)
    def ones_like(self) -> "HashableImage":
        """Create a new HashableImage object filled with ones."""
        if isinstance(self._image, torch.Tensor):
            return HashableImage(torch.ones_like(self._image))
        if isinstance(self._image, np.ndarray):
            return HashableImage(np.ones_like(self._image))
        return HashableImage(
            Image.new(
                self._image.mode,
                self._image.size,
                255 if self._image.mode != "RGB" else (255, 255, 255),
            ),
        )

    @jaxtyped(typechecker=beartype)
    def rgb2bgr(self) -> "HashableImage":
        """Convert the image from RGB to BGR color space in a HashableImage."""
        if isinstance(self._image, np.ndarray):
            return HashableImage(cv2.cvtColor(self._image, cv2.COLOR_RGB2BGR))
        if isinstance(self._image, Image.Image):
            return HashableImage(
                Image.fromarray(
                    cv2.cvtColor(np.asarray(self._image), cv2.COLOR_RGB2BGR),
                ),
            )
        return HashableImage(self._image[:, [2, 1, 0], :, :])

    @jaxtyped(typechecker=beartype)
    def bgr2rgb(self) -> "HashableImage":
        """Convert the image from BGR to RGB color space."""
        if isinstance(self._image, np.ndarray):
            return HashableImage(cv2.cvtColor(self._image, cv2.COLOR_BGR2RGB))
        if isinstance(self._image, Image.Image):
            return HashableImage(
                Image.fromarray(
                    cv2.cvtColor(np.asarray(self._image), cv2.COLOR_BGR2RGB),
                ),
            )
        return HashableImage(self._image[:, [2, 1, 0], :, :])

    @jaxtyped(typechecker=beartype)
    def equalize_hist(self) -> "HashableImage":
        """Equalizes the histogram of the image stored in the HashableImage."""
        if isinstance(self._image, Image.Image):
            return HashableImage(ImageOps.equalize(self._image))
        return HashableImage(cv2.equalizeHist(self.to_gray().numpy()))

    @jaxtyped(typechecker=beartype)
    def __add__(self, other: object) -> "HashableImage":
        """Add a HashableImage object to another HashableImage or Number."""
        if not isinstance(other, HashableImage | Number):
            return NotImplemented
        if isinstance(self._image, torch.Tensor):
            other_value = (
                other.tensor_view()
                if isinstance(other, HashableImage)
                else torch.as_tensor(other)
            )
            return HashableImage(
                (self.tensor_view() + other_value).clamp(0, 1)
            )
        other_value = other if isinstance(other, Number) else other.numpy()
        return HashableImage((self.numpy() + other_value).clip(0, 255))

    @jaxtyped(typechecker=beartype)
    def __sub__(self, other: object) -> "HashableImage":
        """Subtract an image or a scalar and clamp the result."""
        if not isinstance(other, HashableImage | Number):
            return NotImplemented
        if isinstance(self._image, torch.Tensor):
            other_value = (
                other.tensor_view()
                if isinstance(other, HashableImage)
                else torch.as_tensor(other)
            )
            return HashableImage(
                (self.tensor_view() - other_value).clamp(0, 1)
            )
        other_value = other if isinstance(other, Number) else other.numpy()
        return HashableImage((self.numpy() - other_value).clip(0, 255))

    @jaxtyped(typechecker=beartype)
    def __mul__(self, other: object) -> "HashableImage":
        """Multiply the image by another image or a scalar."""
        if not isinstance(other, HashableImage | Number):
            return NotImplemented
        if isinstance(self._image, torch.Tensor):
            self_value = self.tensor_view()
            other_value = (
                other.tensor_view()
                if isinstance(other, HashableImage)
                else torch.as_tensor(other)
            )
            is_bool = self_value.dtype == torch.bool
            output = (self_value * other_value).clamp(0, 1)
            return HashableImage(output.bool() if is_bool else output.float())
        other_value_np: Number | np.ndarray = (
            other if isinstance(other, Number) else other.numpy()
        )
        # in case self is hxwx3 and other hxw, then broadcast
        # helpful for multiplication with binary masks
        self_value = self.numpy()
        is_bool = self_value.dtype == bool
        if (
            isinstance(other_value_np, np.ndarray)
            and len(self_value.shape) == 3
            and len(other_value_np.shape) == 2
        ):
            other_value_np = np.expand_dims(other_value_np, axis=2)
        output = (self_value * other_value_np).clip(0, 255)
        return HashableImage(
            output.astype(bool) if is_bool else output.astype(np.uint8),
        )

    @jaxtyped(typechecker=beartype)
    def __truediv__(self, other: object) -> "HashableImage":
        """Divide the HashableImage object by another object."""
        if not isinstance(other, HashableImage | Number):
            return NotImplemented
        if isinstance(self._image, torch.Tensor):
            other_value = (
                other.tensor_view()
                if isinstance(other, HashableImage)
                else torch.as_tensor(other)
            )
            return HashableImage(
                (self.tensor_view() / other_value).clamp(0, 1)
            )
        other_value = other if isinstance(other, Number) else other.numpy()
        return HashableImage(
            (self.numpy() / other_value).clip(0, 255).astype(np.uint8),
        )

    @jaxtyped(typechecker=beartype)
    def copy(self) -> "HashableImage":
        """Create a copy of a HashableImage object."""
        if isinstance(self._image, torch.Tensor):
            image = HashableImage(self._image.clone())
        else:
            image = HashableImage(self._image.copy())
        image.set_filename(self.get_filename())
        return image

    def summary(self) -> str:
        """Return a verbose summary including content statistics."""
        return (
            f"HashableImage(mode={self._mode}, dtype={self.dtype()}, "
            f"size={self.size()}, mean={self.mean()}, std={self.std()}, "
            f"min={self.min()}, max={self.max()}, "
            f"filename={self.get_filename()})"
        )

    def b64(self, *, open_rb: bool = False) -> str:
        """Convert the image data to a base64 string."""
        if open_rb:
            with Path(self.get_filename()).open("rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        return base64.b64encode(self.bytes()).decode("utf-8")

    @jaxtyped(typechecker=beartype)
    def concat(
        self,
        other: list["HashableImage"],
        mode: Literal["horizontal", "vertical"],
    ) -> "HashableImage":
        """Concatenate multiple images either horizontally or vertically."""
        if isinstance(self._image, torch.Tensor):
            other_value = [img.tensor() for img in other]
            if mode == "horizontal":
                return HashableImage(
                    torch.cat([self.tensor(), *other_value], dim=3),
                )
            return HashableImage(
                torch.cat([self.tensor(), *other_value], dim=2),
            )
        other_value = [img.numpy() for img in other]
        if mode == "horizontal":
            return HashableImage(
                np.concatenate([self.numpy(), *other_value], axis=1),
            )
        return HashableImage(
            np.concatenate([self.numpy(), *other_value], axis=0),
        )

    @jaxtyped(typechecker=beartype)
    def logical_or_reduce(
        self,
        other: list["HashableImage"],
    ) -> "HashableImage":
        """Combine this image with the supplied masks using logical OR."""
        if isinstance(self._image, torch.Tensor):
            other_value = self.to_binary().tensor()
            for img in other:
                other_value = torch.logical_or(
                    other_value,
                    img.to_binary().tensor(),
                )
            return HashableImage(other_value)
        return HashableImage(
            np.logical_or.reduce(
                [self.to_binary().numpy()]
                + [img.to_binary().numpy() for img in other],
            ),
        )

    def __hash__(self) -> int:
        """Cache a hash of the mode, dtype, shape and pixel bytes."""
        if self._cached_hash is not None:
            return self._cached_hash
        mode = self._mode
        if isinstance(self._image, torch.Tensor):
            buf = self._image.contiguous().cpu().numpy().tobytes()
        elif isinstance(self._image, np.ndarray):
            buf = np.ascontiguousarray(self._image).tobytes()
        else:
            buf = np.asarray(self._image).tobytes()
        content = xxhash.xxh3_64_intdigest(buf)
        self._cached_hash = hash((mode, self.dtype(), self.shape, content))
        return self._cached_hash

    def __eq__(self, other: object) -> bool:
        """Check identity and cached hashes before comparing pixels."""
        if self is other:
            return True
        if not isinstance(other, HashableImage):
            return NotImplemented
        if hash(self) != hash(other):
            return False
        left, right = self._image, other._image
        if isinstance(left, torch.Tensor):
            return isinstance(right, torch.Tensor) and torch.equal(left, right)
        if isinstance(left, np.ndarray):
            return isinstance(right, np.ndarray) and np.array_equal(
                left, right
            )
        return (
            isinstance(right, Image.Image)
            and left.mode == right.mode
            and left.size == right.size
            and left.tobytes() == right.tobytes()
        )

    @jaxtyped(typechecker=beartype)
    def crop_from_mask(
        self,
        mask: "HashableImage",
        margin: float = 0.0,
        *,
        normalized: bool = False,
        merge: bool = False,
        verbose: bool = False,
        closing: tuple[int, int] = (0, 0),
        opening: tuple[int, int] = (0, 0),
        area_threshold: float = 0.0,
        number_of_objects: int = -1,
    ) -> "HashableImage":
        """Crop to the mask bounds with an optional fractional margin."""
        return HashableImage(
            crop_from_mask(
                self.to_rgb().numpy(),
                mask.to_binary().numpy(),
                margin=margin,
                normalized=normalized,
                merge=merge,
                verbose=verbose,
                closing=closing,
                opening=opening,
                area_threshold=area_threshold,
                number_of_objects=number_of_objects,
            )
        )

    @jaxtyped(typechecker=beartype)
    def crop_from_points(
        self,
        points: "Points",
        margin: float = 0.0,
        *,
        normalized: bool = False,
        merge: bool = False,
        verbose: bool = False,
        closing: tuple[int, int] = (0, 0),
        opening: tuple[int, int] = (0, 0),
        area_threshold: float = 0.0,
        number_of_objects: int = -1,
    ) -> "HashableImage":
        """Crop to the bounds of the points using their binary mask."""
        return self.crop_from_mask(
            points.to_mask(),
            margin=margin,
            normalized=normalized,
            merge=merge,
            verbose=verbose,
            closing=closing,
            opening=opening,
            area_threshold=area_threshold,
            number_of_objects=number_of_objects,
        )

    @jaxtyped(typechecker=beartype)
    def crop_from_bbox(
        self,
        bboxes: "HashableList[BoundingBox]",
    ) -> "HashableImage":
        """Crop to the combined bounds of the given boxes."""
        # set bbox to the size of the image in case it is bigger, for both float and int
        return HashableImage(
            crop_from_bbox(
                self.to_rgb().numpy(),
                [bbox.xyxyn for bbox in bboxes.to_list()],
                is_normalized=True,
            )
        )

    @jaxtyped(typechecker=beartype)
    def uncrop_from_bbox(
        self,
        base: "HashableImage",
        bboxes: "HashableList[BoundingBox]",
        *,
        resize: bool = False,
        blend_width: int = 10,
    ) -> "HashableImage":
        """Paste the crop into the base image at the given bounds."""
        is_normalized = True
        _bboxes = [bbox.xyxyn for bbox in bboxes.to_list()]
        return HashableImage(
            uncrop_from_bbox(
                base.to_rgb().numpy(),
                self.to_rgb().numpy(),
                _bboxes,
                resize=resize,
                is_normalized=is_normalized,
                blend_width=blend_width,
            )
        )

    @jaxtyped(typechecker=beartype)
    def mask2bbox(
        self,
        margin: float,
        *,
        normalized: bool = False,
        merge: bool = False,
        verbose: bool = True,
        closing: tuple[int, int] = (0, 0),
        opening: tuple[int, int] = (0, 0),
        area_threshold: float = 0.0,
        number_of_objects: int = -1,
    ) -> "HashableList[BoundingBox]":
        """Convert a mask image to a bounding box in HashableList format."""
        _bbox = mask2bbox(
            self.to_binary().numpy(),
            margin=margin,
            normalized=normalized,
            merge=merge,
            verbose=verbose,
            closing=closing,
            opening=opening,
            area_threshold=area_threshold,
            number_of_objects=number_of_objects,
        )
        size = self.size()
        return HashableList(
            [
                BoundingBox(
                    xmin=box[0],
                    ymin=box[1],
                    xmax=box[2],
                    ymax=box[3],
                    image_size=size,
                )
                for box in _bbox
            ],
        )

    @jaxtyped(typechecker=beartype)
    def mask2squaremask(
        self,
        margin: float,
        *,
        merge: bool = False,
        verbose: bool = True,
        closing: tuple[int, int] = (0, 0),
        opening: tuple[int, int] = (0, 0),
        area_threshold: float = 0.0,
        number_of_objects: int = -1,
    ) -> "HashableImage":
        """Fill the mask's bounding boxes with the requested margin."""
        return HashableImage(
            mask2squaremask(
                self.to_binary().numpy(),
                margin=margin,
                merge=merge,
                verbose=verbose,
                closing=closing,
                opening=opening,
                area_threshold=area_threshold,
                number_of_objects=number_of_objects,
            )
        )

    @jaxtyped(typechecker=beartype)
    def blend(
        self,
        mask: "HashableImage",
        alpha: float,
        *,
        with_bbox: bool,
        merge_bbox: bool = True,
    ) -> "HashableImage":
        """Blend this image with a mask and optionally draw its bounds."""
        if mask.sum() == 0:
            with_bbox = False
        return HashableImage(
            mask_blend(
                self.to_rgb().numpy(),
                mask.numpy(),
                alpha,
                with_bbox=with_bbox,
                merge_bbox=merge_bbox,
            )
        )

    @jaxtyped(typechecker=beartype)
    def morphology_ex(
        self,
        operation: Literal["erode", "dilate", "open", "close"],
        kernel: Float[np.ndarray, "k k"],
    ) -> "HashableImage":
        """Perform morphological operations on an image."""
        # https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
        _operation = getattr(cv2, f"MORPH_{operation.upper()}")
        return HashableImage(
            morphology_ex(self.to_binary().numpy(), _operation, kernel),
        )

    @jaxtyped(typechecker=beartype)
    def center_pad(
        self,
        image_size: ImageSize,
        fill: int = 0,
    ) -> "HashableImage":
        """Center pad an image to a specified size with a specified fill value."""
        return HashableImage(
            center_pad(self.to_rgb().numpy(), image_size, fill)
        )

    @staticmethod
    @jaxtyped(typechecker=beartype)
    def make_image_grid(
        images: "dict[str, list[HashableImage]] | HashableDict[str, HashableList[HashableImage]]",
        *,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        with_text: bool = False,
        verbose: bool = False,
        output: str | None = None,
    ) -> "HashableImage":
        """Arrange labeled groups of images into a grid."""
        image_as_list: dict[str, list[HashableImage]] = {
            key: list(imgs) for key, imgs in images.items()
        }
        max_images = max(len(imgs) for imgs in image_as_list.values())
        for imgs in image_as_list.values():
            if len(imgs) < max_images:
                imgs.extend([imgs[0].zeros_like()] * (max_images - len(imgs)))
        # all images should have the same size, otherwise pad them with zeros to the max size
        max_height = max(
            img.size().height
            for imgs in image_as_list.values()
            for img in imgs
        )
        max_width = max(
            img.size().width for imgs in image_as_list.values() for img in imgs
        )
        new_size = ImageSize(height=max_height, width=max_width)
        for imgs in image_as_list.values():
            for idx, img in enumerate(imgs):
                if img.size() != new_size:
                    imgs[idx] = img.center_pad(new_size)

        # each index in the list is a different row
        all_images = []
        if orientation == "horizontal":
            # For horizontal orientation, stack images column-wise
            # Each column contains all images from one key
            nrows = len(image_as_list)
            ncols = max_images
            # all the first images from each key, then the second images from each key, etc.
            for imgs in image_as_list.values():
                all_images.extend([img.pil() for img in imgs])
        else:
            # For vertical orientation, stack images row-wise
            # Each row contains all images from one key
            nrows = max_images
            ncols = len(image_as_list)
            for idx in range(nrows):
                for key in image_as_list:
                    all_images.append(image_as_list[key][idx].pil())

        grid = make_image_grid(all_images, rows=nrows, cols=ncols)
        if with_text:
            grid = Image.fromarray(
                create_text(
                    np.asarray(grid),
                    texts=list(image_as_list.keys()),
                    orientation=orientation,
                ),
            )

        image_grid = HashableImage(grid)
        if output is not None:
            image_grid.save(output)
        if verbose:
            logger.log(f"{image_grid=} grid saved to {output}", stack_offset=3)
        return image_grid

    @jaxtyped(typechecker=beartype)
    def set_minmax(self, _min: float, _max: float, /) -> "HashableImage":
        """Set the minimum and maximum values of the image."""
        data = self.tensor()
        data = (data - data.min()) / (data.max() - data.min())
        data = data * (_max - _min) + _min
        return HashableImage(data)

    @jaxtyped(typechecker=beartype)
    def __setitem__(
        self, mask: "HashableImage", value: float, /
    ) -> "HashableImage":
        """Set the pixel values of the image based on a mask."""
        if value < 0 or value > 1:
            msg = "Value must be between 0 and 1"
            raise ValueError(msg)
        # `self.tensor()` is now safe-by-default (returns an independent
        # clone), so in-place masked assignment cannot leak back into
        # `self._image`.
        image_pt = self.tensor()
        mask_pt = mask.to_binary().tensor()
        image_pt[mask_pt.expand_as(image_pt)] = value
        return HashableImage(image_pt)


# Preserve the OpenCV spelling for callers of earlier releases.
setattr(HashableImage, cv2.morphologyEx.__name__, HashableImage.morphology_ex)
