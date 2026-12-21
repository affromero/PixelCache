from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from klogr import get_logger
from PIL import Image, ImageDraw, ImageFont

from .image import ImageSize, read_image

logger = get_logger()


@lru_cache(maxsize=64)
def _cached_truetype(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    """Memoize `ImageFont.truetype` by `(path, integer-size)`.

    FreeTypeFont objects are immutable and reusable. Constructing them
    is the dominant cost when rendering many text labels at the same
    font/size — caching gives a clear win in tight loops without
    forcing callers to do their own bookkeeping.
    """
    return ImageFont.truetype(font_path, size)


@jaxtyped(typechecker=beartype)
def get_font(font_path: str, text_size: float) -> ImageFont.FreeTypeFont:
    """Return a cached `FreeTypeFont` for `(font_path, round(text_size))`.

    Args:
        font_path: Local path to a `.ttf` / `.otf` file.
        text_size: Pixel size (rounded to int before caching).

    Returns:
        Cached `ImageFont.FreeTypeFont` instance.

    Raises:
        RuntimeError: If `font_path` does not exist.

    """
    if not Path(font_path).is_file():
        msg = f"Font file not found {font_path}"
        raise RuntimeError(msg)
    return _cached_truetype(font_path, round(text_size))


@jaxtyped(typechecker=beartype)
def get_font_path(font: str = "JetBrainsMono-Regular", /) -> str:
    """Retrieve the file path of a specified font.

    This function accepts a font name as a string and returns the file path
        of the corresponding font file. If the font file does not exist, a
        TypeError is raised.

    Args:
        font (str): The name of the font for which the file path is to be
            retrieved.

    Returns:
        str: The file path of the font file corresponding to the input font
            name.

    """
    font_path = Path(__file__).parent.parent / "fonts" / f"{font}.ttf"
    if not font_path.exists():
        msg = f"File {font_path!s} not found. Please check path"
        raise TypeError(msg)
    return str(font_path)


@jaxtyped(typechecker=beartype)
def create_text(
    img_path: str | Path | np.ndarray,
    texts: list[str],
    background: str = "white",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    font_path: str | Path | None = None,
) -> np.ndarray:
    """Generate an image with texts displayed on it based on provided.

        parameters.

    Args:
        img_path (str | np.array): Path to the image file or a numpy array
            representing the image.
        texts (List[str]): List of strings containing the texts to be
            displayed on the image.
        background (str): Background color of the image. Defaults to
            'white'.
        orientation (str): Orientation of the text, either 'horizontal' or
            'vertical'. Defaults to 'horizontal'.
        font_path (str): Path to the font file to be used for the text.
            Defaults to 'JetBrainsMono-ExtraBold'.

    Returns:
        np.array: A numpy array representing the image with the specified
            texts displayed on it.

    """
    foreground_tuple = (0, 0, 0) if background == "white" else (255, 255, 255)
    background_tuple = (255, 255, 255) if background == "white" else (0, 0, 0)

    if font_path is None:
        font_path = get_font_path()

    font_path = str(Path(font_path).absolute())
    if not Path(font_path).is_file():
        msg = f"Font file not found {font_path}"
        raise RuntimeError(msg)

    if isinstance(img_path, str | Path):
        image = read_image(img_path)
    else:
        image = img_path

    if torch.is_tensor(image):
        msg = f"str, or Image, or numpy array expected, got {type(image)}"
        raise RuntimeError(
            msg,
        )
    if image.ndim != 3:
        msg = f"expected HxWx3 arrays, got shape {image.shape}"
        raise ValueError(msg)

    if orientation not in ["horizontal", "vertical"]:
        msg = f"Text orientation {orientation} not supported"
        raise RuntimeError(msg)

    if orientation == "horizontal":
        image = np.rot90(image, k=-1)
        texts.reverse()

    labels = []
    # first get the best size for all texts
    sizes = []
    for text in texts:
        _, font_size = display_string(
            text=text,
            size=ImageSize(
                height=image.shape[0],
                width=image.shape[1] // len(texts),
            ),
            font_path=font_path,
        )
        sizes.append(font_size)
    best_size = min(sizes)
    for text in texts:
        disp_str = display_string(
            text=text,
            size=ImageSize(
                height=image.shape[0],
                width=image.shape[1] // len(texts),
            ),
            background=background_tuple,
            foreground=foreground_tuple,
            font_path=font_path,
            force_size=best_size,
        )[0]
        labels.append(np.asarray(disp_str))
    white_image = np.hstack(labels)
    white_image = remove_white_text(white_image)
    image = np.vstack((white_image, image))

    if orientation == "horizontal":
        image = np.rot90(image, k=1)
    return image


def textsize(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    """Get the size of the text when rendered with the specified font."""
    # im = Image.new(mode="P", size=(0, 0))
    # draw = ImageDraw.Draw(im)
    # _, _, width, height = draw.textbbox((0, 0), text=text, font=font)
    # return width, height
    _, _, width, height = font.getbbox(text)
    return round(width), round(height)


def _wrap_text_to_width(
    *,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """Wrap text to ``max_width``, splitting oversized words if needed."""
    lines: list[str] = []
    for raw_line in text.split("\n"):
        words = raw_line.split()
        if not words:
            lines.append("")
            continue
        current_line = ""
        for word in words:
            test_line = (
                word if current_line == "" else f"{current_line} {word}"
            )
            width, _ = textsize(test_line, font=font)
            if width <= max_width:
                current_line = test_line
                continue
            if current_line != "":
                lines.append(current_line)
            current_line = word
            while (
                textsize(current_line, font=font)[0] > max_width
                and len(current_line) > 1
            ):
                split_at = len(current_line) - 1
                while (
                    split_at > 1
                    and textsize(current_line[:split_at], font=font)[0]
                    > max_width
                ):
                    split_at -= 1
                lines.append(current_line[:split_at])
                current_line = current_line[split_at:]
        lines.append(current_line)
    return lines or [""]


def _wrapped_text_extent(
    *,
    lines: list[str],
    font: ImageFont.FreeTypeFont,
) -> tuple[int, int, int]:
    """Return ``(max_width, line_height, total_height)`` for wrapped text."""
    line_height = max(textsize("Ag", font=font)[1], 1)
    max_width = max(textsize(line, font=font)[0] for line in lines)
    return max_width, line_height, line_height * len(lines)


@jaxtyped(typechecker=beartype)
def display_string(
    *,
    text: str,
    size: ImageSize,
    font_path: str | None = None,
    justification: str = "center",
    force_size: int | None = None,
    background: tuple[int, int, int] = (255, 255, 255),
    foreground: tuple[int, int, int] = (0, 0, 0),
    words_per_line: int | None = None,
    scale_font_size: float = 0.5,
    padding: int = 0,
) -> tuple[Image.Image, int]:
    """Create a black image with wrapped text, adjusting the font size and justification.

    Args:
        text (str): Text to display on the image.
        size (ImageSize): Width and height of the image.
        justification (str): Justification for the text ('left', 'center', 'right').
        font_path (str): Path to the font file to use. Defaults to None.
        font_size (int): Font size of the text.
        background (Tuple[int, int, int], optional): Background color of the image. Defaults to (255, 255, 255).
        foreground (Tuple[int, int, int], optional): Foreground color of the text. Defaults to (0, 0, 0).
        words_per_line (int, optional): Number of words per line. Defaults to None.
        padding: Inner padding in pixels on every side. Defaults to 0.

    Returns:
        Image.Image: A PIL Image object with the text rendered on it.
        int: The font size used for rendering the text.

    """
    if font_path is None:
        font_path = get_font_path()
    # Create a black image
    _image_size = (size.width, size.height)
    img = Image.new("RGB", _image_size, color=background)
    draw = ImageDraw.Draw(img)
    inner_padding = max(0, padding)
    available_width = max(1, _image_size[0] - 2 * inner_padding)
    available_height = max(1, _image_size[1] - 2 * inner_padding)

    # Text Wrapping
    if words_per_line is not None:
        # introduce "\n" every words_per_line words
        text_words = text.split(" ")
        text = "\n".join(
            [
                " ".join(text_words[i : i + words_per_line])
                for i in range(0, len(text_words), words_per_line)
            ]
        )

    if force_size is not None:
        font_size = max(1, force_size)
    else:
        # Load the default font
        initial_font_size = font_size = 5  # will be increase to fit the text
        last_good_size = font_size
        while True:
            font = ImageFont.truetype(font_path, size=font_size)
            wrapped_lines = _wrap_text_to_width(
                text=text,
                font=font,
                max_width=available_width,
            )
            max_width, _, total_height = _wrapped_text_extent(
                lines=wrapped_lines,
                font=font,
            )
            if max_width > available_width or total_height > available_height:
                break
            last_good_size = font_size
            font_size = max(
                initial_font_size, font_size + 1
            )  # Increase font size until it fits

        font_size = max(
            1,
            round(last_good_size * scale_font_size),
        )  # Slightly reduce font size for better fit
    font = ImageFont.truetype(font_path, size=font_size)

    lines = _wrap_text_to_width(
        text=text,
        font=font,
        max_width=available_width,
    )

    # Determine vertical position for central alignment
    _, line_height, total_height = _wrapped_text_extent(lines=lines, font=font)
    current_y = inner_padding + max(0, (available_height - total_height) // 2)

    # Draw text onto the image
    for line in lines:
        width, height = textsize(line, font=font)
        if justification == "center":
            x = inner_padding + (available_width - width) // 2
        elif justification == "right":
            x = inner_padding + available_width - width
        else:
            x = inner_padding  # 'left' justification is default

        draw.text((x, current_y), line, font=font, fill=foreground)
        current_y += max(height, line_height)

    return img, font_size


@jaxtyped(typechecker=beartype)
def remove_white_text(image: np.ndarray) -> np.ndarray:
    """Remove white text from the top and bottom of an image.

    This function accepts an image in the form of a NumPy array, checks if
        the input is a string or a PIL Image,
    removes any white text present at the top and bottom of the image, and
        returns the modified image.

    Args:
        image (np.ndarray): A NumPy array representing an image. The
            function checks if this is a string or a PIL Image.

    Returns:
        np.ndarray: The modified image as a NumPy array, with white text
            removed from the top and bottom.

    """
    for start_row in range(image.shape[0]):
        if not (image[start_row] == 255).all().item():
            break
    for end_row in range(image.shape[0] - 1, -1, -1):
        if not (image[end_row] == 255).all().item():
            break
    return image[start_row - 2 : min(end_row + 2, image.shape[0] - 1)]


@jaxtyped(typechecker=beartype)
def draw_text(
    image: np.ndarray | Image.Image,
    text: str,
    position: tuple[int, int],
    font_path: str | Path | None = None,
    font_size: float = 20.0,
    *positional_color: tuple[int, int, int],
    color: tuple[int, int, int] | None = None,
) -> np.ndarray | Image.Image:
    """Draw text on an image using the requested font and color.

    Args:
        image (Union[np.ndarray, PIL.Image.Image]): The input image, which
            can either be a NumPy array or a PIL Image object.
        text (str): The text to be drawn on the image.
        position (Tuple[int, int]): A tuple containing the x and y
            coordinates where the text should be drawn.
        font_path (str, optional): The font file to be used for drawing the
            text. Defaults to 'default_font_path'.
        font_size (float, optional): The size of the font to be used for
            drawing the text. Defaults to 20.0.
        positional_color: Optional sixth positional argument for older callers.
        color (Tuple[int, int, int], optional): The color of the text to be
            drawn on the image. Defaults to white (255, 255, 255).

    Returns:
        Union[np.ndarray, PIL.Image.Image]: The modified image with the text
            drawn on it. The return type matches the input type: if a NumPy
            array was input, a NumPy array is returned; if a PIL Image
            object was input, a PIL Image object is returned.

    """
    if len(positional_color) > 1 or (positional_color and color is not None):
        msg = "draw_text accepts only one color"
        raise TypeError(msg)
    if positional_color:
        color = positional_color[0]
    if color is None:
        color = (255, 255, 255)
    if isinstance(image, Image.Image):
        is_pil = True
        image = np.asarray(image)
    else:
        is_pil = False
    if font_path is None:
        font_path = get_font_path()
    font = get_font(str(font_path), font_size)
    image = Image.fromarray(image)
    draw = ImageDraw.Draw(image)
    draw.text(position, text, font=font, fill=color)
    if is_pil:
        return image
    return np.asarray(image)
