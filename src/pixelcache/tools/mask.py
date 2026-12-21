import sys
from typing import Literal, overload

import cv2
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int64, UInt8, jaxtyped
from klogr import get_logger
from PIL import Image

from pixelcache.tools.bbox import bbox_iou, crop_from_bbox
from pixelcache.tools.draw import draw_bbox
from pixelcache.tools.image import (
    ImageSize,
    numpy2tensor,
    resize_image,
    tensor2numpy,
    to_binary,
)

logger = get_logger()


@overload
def remove_disconnected_regions(
    masks: Bool[np.ndarray, "h w"],
    area_thresh: float | list[float] = 0.0,
    /,
) -> Bool[np.ndarray, "h w"]: ...


@overload
def remove_disconnected_regions(
    masks: list[Bool[np.ndarray, "h w"]],
    area_thresh: float | list[float] = 0.0,
    /,
) -> list[Bool[np.ndarray, "h w"]]: ...


@jaxtyped(typechecker=beartype)
def remove_disconnected_regions(
    masks: list[Bool[np.ndarray, "h w"]] | Bool[np.ndarray, "h w"],
    area_thresh: float | list[float] = 0.0,
    /,
) -> list[Bool[np.ndarray, "h w"]] | Bool[np.ndarray, "h w"]:
    """Filter masks while preserving the input's array or list shape."""
    if area_thresh == 0.0:
        return masks
    items = [masks] if isinstance(masks, np.ndarray) else masks
    if isinstance(area_thresh, list):
        if len(area_thresh) != len(items):
            msg = "area_thresh must have one entry per mask"
            raise ValueError(msg)
        area_thresh_list = area_thresh
    else:
        area_thresh_list = [area_thresh] * len(items)

    if any(i >= 1.0 or i < 0 for i in area_thresh_list):
        msg = "area_thresh should be between 0 and 1, just a percentage of the total area"
        raise ValueError(
            msg,
        )

    fine_masks: list[Bool[np.ndarray, "h w"]] = []
    for mask, area_rel in zip(items, area_thresh_list, strict=True):
        mask_removed: Bool[np.ndarray, "h w"] = remove_small_regions(
            mask,
            area_thresh=area_rel,
            mode="holes",
        )[0]
        mask_removed = remove_small_regions(
            mask_removed,
            area_thresh=area_rel,
            mode="islands",
        )[0]
        fine_masks.append(mask_removed)
    if isinstance(masks, np.ndarray):
        return fine_masks[0]
    return fine_masks


@jaxtyped(typechecker=beartype)
def morphology_ex(
    mask: Bool[np.ndarray, "h w"],
    mode: int,
    kernel: Float[np.ndarray, "n n"],
    /,
    *,
    struct: str | None = None,
) -> Bool[np.ndarray, "h w"]:
    """Apply a morphological operation to a binary image mask.

    This function performs a morphological operation (specified by the mode)
        on a binary image mask using a given structuring element (kernel).
        The type of structuring element can be optionally specified.

    Args:
        mask (Union[PIL.Image.Image, np.ndarray]): A binary image mask,
            either as a PIL Image or a NumPy array.
        mode (int): An integer specifying the morphological operation mode.
        kernel (np.ndarray): A NumPy array representing the structuring
            element for the operation.
        struct (Optional[str]): An optional parameter specifying the type of
            structuring element to use. Defaults to None.

    Returns:
        Union[PIL.Image.Image, np.ndarray]: The morphologically transformed
            mask, either as a PIL Image or a NumPy array.

    """
    mask255 = (mask * 255).astype(np.uint8)
    if struct == "ellipse":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask255, mode, kernel).astype(bool)


# Preserve the OpenCV spelling for callers of earlier releases.
setattr(sys.modules[__name__], cv2.morphologyEx.__name__, morphology_ex)


@jaxtyped(typechecker=beartype)
def mask2bbox(
    binary_mask: Bool[np.ndarray, "h w"],
    /,
    margin: float,
    *,
    normalized: bool = False,
    merge: bool = False,
    verbose: bool = True,
    closing: tuple[int, int] = (0, 0),
    opening: tuple[int, int] = (0, 0),
    area_threshold: float = 0.0,
    number_of_objects: int = -1,
) -> list[tuple[float, float, float, float]]:
    """Convert a numpy image mask into bounding boxes.

    This function takes a numpy image mask and converts it into bounding
        boxes. It also allows for various image processing operations such
        as opening, closing, and merging masks.

    Args:
        binary_mask: A binary image mask to convert into bounding boxes.
        margin (float): A value to adjust the bounding box size.
        normalized (bool): Whether to return normalized bounding box
            coordinates.
        merge (bool): Whether to merge overlapping bounding boxes.
        verbose (bool): A flag for verbose output.
        closing (tuple): Two integers specifying the closing operation
            parameters.
        opening (tuple): Two integers specifying the opening operation
            parameters.
        area_threshold (float): A value to remove disconnected regions based
            on area.
        **kwargs: Additional keyword arguments.

    Returns:
        list: A list of tuples containing integer or float values
            representing the bounding boxes. x1, y1, x2, y2.

    """
    if area_threshold > 0:
        binary_mask = remove_disconnected_regions(
            [binary_mask], area_threshold
        )[0]
    # connected components
    if sum(opening) > 0:
        binary_mask = morphology_ex(
            binary_mask, cv2.MORPH_OPEN, np.ones(opening)
        )
    if sum(closing) > 0:
        binary_mask = morphology_ex(
            binary_mask, cv2.MORPH_CLOSE, np.ones(closing)
        )
    if not merge:
        mask_list = reduce_masks(
            binary_mask,
            number_of_objects=number_of_objects,
            verbose=verbose,
        )
    else:
        mask_list = [binary_mask]
    bboxes = []
    for image in mask_list:
        rows = np.any(image, axis=1)
        cols = np.any(image, axis=0)
        try:
            ymin, ymax = np.where(rows)[0][[0, -1]]
            xmin, xmax = np.where(cols)[0][[0, -1]]
        except IndexError:
            if verbose:
                logger.warning("No bbox found")
            ymin, ymax, xmin, xmax = 0, 0, 0, 0
        # big margin for small bbox, small margin for big bbox
        h, w = image.shape
        bbox_h = ymax - ymin
        bbox_w = xmax - xmin
        ymin = max(0, ymin - bbox_h * margin)
        ymax = min(h, ymax + bbox_h * margin)
        if ymin == ymax:
            # too small
            continue
        xmin = max(0, xmin - bbox_w * margin)
        xmax = min(w, xmax + bbox_w * margin)
        if xmin == xmax:
            # too small
            continue
        bbox = (
            int(np.round(xmin)),
            int(np.round(ymin)),
            int(np.round(xmax)),
            int(np.round(ymax)),
        )
        bboxes.append(bbox)
    # Check if bboxes overlap when margin is enabled. The original
    # called `torch.LongTensor(bboxes[i])` twice per pair — O(n²)
    # allocations. Hoist the full batch once, then slice 1-element
    # views for each IoU call (`bbox_iou` only supports 1x1 pairs).
    if len(bboxes) > 1:
        boxes_t = torch.tensor(bboxes, dtype=torch.long)
        n = len(bboxes)
        for i in range(n - 1):
            for j in range(i + 1, n):
                if (
                    bbox_iou(boxes_t[i : i + 1], boxes_t[j : j + 1])[0][
                        0
                    ].item()
                    > 0
                ):
                    merge_box = (
                        min(bboxes[i][0], bboxes[j][0]),
                        min(bboxes[i][1], bboxes[j][1]),
                        max(bboxes[i][2], bboxes[j][2]),
                        max(bboxes[i][3], bboxes[j][3]),
                    )
                    bboxes[i] = bboxes[j] = merge_box
        bboxes = list(set(bboxes))
    if normalized:
        bboxes = [
            (
                bbox[0] / image.shape[1],
                bbox[1] / image.shape[0],
                bbox[2] / image.shape[1],
                bbox[3] / image.shape[0],
            )
            for bbox in bboxes
        ]
    if merge and len(bboxes) > 0:
        # get min and max
        xmin = min(_bbox[0] for _bbox in bboxes)
        ymin = min(_bbox[1] for _bbox in bboxes)
        xmax = max(_bbox[2] for _bbox in bboxes)
        ymax = max(_bbox[3] for _bbox in bboxes)
        bboxes = [(xmin, ymin, xmax, ymax)]
    return [
        (
            float(_bbox[0]),
            float(_bbox[1]),
            float(_bbox[2]),
            float(_bbox[3]),
        )
        for _bbox in bboxes
    ]


@jaxtyped(typechecker=beartype)
def bbox2mask(
    bbox: list[tuple[float, float, float, float]],
    image_size: ImageSize,
) -> Bool[np.ndarray, "h w"]:
    """Generate a binary mask from bounding boxes within `image_size`.

    Args:
        bbox: List of `(x1, y1, x2, y2)` boxes. Floats are treated as
            normalized coordinates in `[0, 1]`.
        image_size: Target mask dimensions.

    Returns:
        Bool mask of shape `(image_size.height, image_size.width)`,
        `True` inside any bounding box.

    """
    height, width = image_size.height, image_size.width
    zeros = np.zeros((height, width), dtype=bool)
    for box in bbox:
        if isinstance(box[0], float):
            if box[0] > 1 or box[1] > 1 or box[2] > 1 or box[3] > 1:
                msg = (
                    f"box is not normalized. {box}, image size: "
                    f"{image_size} - it should be normalized [0, 1]"
                )
                raise ValueError(msg)
            box = (
                round(box[0] * width),
                round(box[1] * height),
                round(box[2] * width),
                round(box[3] * height),
            )
        box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        zeros[box[1] : box[3], box[0] : box[2]] = True
    return zeros


@jaxtyped(typechecker=beartype)
def mask2squaremask(
    mask: Bool[np.ndarray, "h w"],
    margin: float,
    *,
    merge: bool = False,
    verbose: bool = True,
    closing: tuple[int, int] = (0, 0),
    opening: tuple[int, int] = (0, 0),
    area_threshold: float = 0.0,
    number_of_objects: int = -1,
) -> Bool[np.ndarray, "h w"]:
    """Convert a mask image into a square mask image with a specified margin.

    This function takes a mask image and converts it into a square mask
        image by adding a margin around the bounding box of the original
        mask.

    Args:
        mask (np.ndarray): The original mask image.
        margin (float): The margin to be added around the bounding box of
            the mask.
        **kwargs: Additional keyword arguments.

    Returns:
        np.ndarray: A square mask image with the specified margin added
            around the bounding box of the original mask.

    """
    bbox = mask2bbox(
        mask,
        margin=margin,
        normalized=True,
        merge=merge,
        verbose=verbose,
        closing=closing,
        opening=opening,
        area_threshold=area_threshold,
        number_of_objects=number_of_objects,
    )
    return bbox2mask(bbox, ImageSize.from_image(mask))


@jaxtyped(typechecker=beartype)
def resize_squaremask(
    mask: Bool[np.ndarray, "h w"],
    size: ImageSize,
    *,
    merge: bool = False,
    verbose: bool = True,
    closing: tuple[int, int] = (0, 0),
    opening: tuple[int, int] = (0, 0),
    area_threshold: float = 0.0,
    number_of_objects: int = -1,
) -> Bool[np.ndarray, "h1 w1"]:
    """Resize an image mask to a square shape.

    This function takes in an image mask and resizes it to a square shape
        based on the specified size.
    It first resizes the image using the 'nearest-exact' mode and then
        converts it into a square mask with a specified background value.

    Args:
        mask (np.ndarray): The input image mask to be resized.
        size (ImageSize): The desired size of the square mask.
        merge: Combine the bounding boxes into one.
        verbose: Log mask processing.
        closing: Morphological closing kernel size.
        opening: Morphological opening kernel size.
        area_threshold: Minimum region area.
        number_of_objects: Maximum number of objects to keep.

    Returns:
        np.ndarray: The resized square mask.

    """
    mask_pt = numpy2tensor(mask)
    mask_pt = resize_image(mask_pt, size, mode="nearest-exact")
    return mask2squaremask(
        tensor2numpy(mask_pt, output_type=bool),
        0.0,
        merge=merge,
        verbose=verbose,
        closing=closing,
        opening=opening,
        area_threshold=area_threshold,
        number_of_objects=number_of_objects,
    )


@jaxtyped(typechecker=beartype)
def reduce_masks(
    mask: Bool[np.ndarray, "h w"],
    *,
    number_of_objects: int = -1,
    closing: tuple[int, int] = (0, 0),
    opening: tuple[int, int] = (0, 0),
    area_threshold: float = 0.0,
    merge: bool = False,
    verbose: bool = True,
) -> list[Bool[np.ndarray, "h w"]]:
    """Simplify an image mask by applying morphological operations.

    This function takes an image mask or a boolean numpy array as input and
        applies various morphological operations
    to reduce the number of objects in the mask. It can perform operations
        like opening, closing, area thresholding,
    and merging of objects.

    Args:
        mask (Union[Image.Image, np.ndarray]): Input mask as an Image.Image
            object or a boolean numpy array.
        number_of_objects (int, optional): Number of objects to keep in the
            mask. Defaults to -1, which keeps all objects.
        closing (Tuple[int, int], optional): Tuple specifying the kernel
            size for morphological closing operation. Defaults to None.
        opening (Tuple[int, int], optional): Tuple specifying the kernel
            size for morphological opening operation. Defaults to None.
        area_threshold (int, optional): Minimum area threshold for connected
            components to be retained. Defaults to None.
        merge (bool, optional): Boolean flag to merge adjacent objects.
            Defaults to False.
        verbose (bool, optional): Boolean flag to enable/disable verbose
            logging. Defaults to False.

    Returns:
        List[np.ndarray]: A list of boolean numpy arrays representing the
            reduced masks after applying the specified operations.

    """
    # count the number of separated bynary objects
    if isinstance(mask, Image.Image):
        mask_np: Bool[np.ndarray, "h w"] = np.asarray(to_binary(mask))
    else:
        mask_np = mask
    if sum(opening) > 0:
        mask_np = morphology_ex(mask_np, cv2.MORPH_OPEN, np.ones(opening))
    if sum(closing) > 0:
        mask_np = morphology_ex(mask_np, cv2.MORPH_CLOSE, np.ones(closing))
    if area_threshold > 0:
        mask_np = remove_disconnected_regions([mask_np], area_threshold)[0]
    num_objects = cv2.connectedComponents((mask_np * 255).astype(np.uint8))[0]
    # bboxes = mask2bbox(mask_np, margin=margin)
    # num_objects = len(bboxes)
    if number_of_objects == -1:
        if verbose:
            logger.debug(f"Found {num_objects - 1} objects.")
    elif num_objects >= number_of_objects + 1:  # +1 for the background
        if verbose:
            logger.debug(
                f"Found {num_objects - 1} objects, but only {number_of_objects} are allowed. Keeping the {number_of_objects} largest objects.",
            )
        # only keep the largest objects
        mask_np = keep_n_largest_components(mask_np, n=number_of_objects)
    elif verbose:
        logger.error(
            f"Found {num_objects - 1} objects, and only {number_of_objects} are allowed.",
        )
    # separate the connectedcomponent in different masks
    mask_segm: UInt8[np.ndarray, "h w"] = cv2.connectedComponentsWithStats(
        (mask_np * 255).astype(np.uint8),
    )[1]
    # split segm into different masks
    mask_list: list[Bool[np.ndarray, "h w"]] = []
    for i in range(1, mask_segm.max() + 1):
        mask_i: Bool[np.ndarray, "h w"] = np.zeros_like(mask_np)
        mask_i[mask_segm == i] = True
        if merge and len(mask_list) > 0:
            mask_i = np.logical_or(mask_i, mask_list[-1])
        mask_list.append(mask_i)
    if merge:
        mask_list = [mask_list[-1]]
    return mask_list


@jaxtyped(typechecker=beartype)
def keep_n_largest_components(
    binary_mask: Bool[np.ndarray, "h w"],
    n: int,
) -> Bool[np.ndarray, "h w"]:
    """Select the n largest connected components from a binary mask image.

    This function takes a binary mask image and an integer n as input and
    returns a new binary mask image containing only the n largest connected
    components from the input mask.

    Args:
        binary_mask (np.array): A boolean NumPy array representing the
            binary mask image.
        n (int): An integer specifying the number of largest connected
            components to keep.

    Returns:
        np.array: A boolean NumPy array representing the binary mask image
            containing
        only the n largest connected components.

    """
    # Find connected components
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )

    # Calculate the size of each connected component
    component_sizes = stats[1:, cv2.CC_STAT_AREA]

    # Find the indices of the N largest connected components
    largest_component_indices = (
        np.argsort(component_sizes)[-n:] + 1
    )  # Adding 1 because stats includes the background label

    # Create a new binary mask with the N largest connected components
    largest_components_mask = np.isin(labels, largest_component_indices)

    return largest_components_mask.astype(bool)


@jaxtyped(typechecker=beartype)
def remove_small_regions(
    mask: Bool[np.ndarray, "h w"],
    area_thresh: float,
    mode: Literal["holes", "islands"],
    connectivity: int = 8,
) -> tuple[Bool[np.ndarray, "h w"], bool]:
    """Removes small disconnected regions in a binary mask based on the specified mode.

    This function operates on a binary mask, removing regions that are smaller than a
    specified area threshold. The mode determines whether to remove small background
    regions (holes) or small foreground regions (islands).

    Args:
        mask (np.array): A binary mask with 1s indicating the foreground and 0s
            indicating the background.
        area_thresh (float): The minimum area (in percentage of the image area) for regions to be retained.
            Regions smaller than this threshold will be removed.
        mode (Literal["holes", "islands"]): Specifies the type of regions to remove:
            - "holes": Removes small background regions (0s) completely surrounded by
              foreground (1s).
            - "islands": Removes small foreground regions (1s) completely surrounded by
              background (0s).

    Returns:
        Tuple[np.array, bool]: A tuple containing:
            - The modified mask with small regions removed.
            - A boolean indicating whether the mask was modified (True if changes were made).

    """
    image_area = mask.shape[0] * mask.shape[1]
    if area_thresh > 1:
        msg = f"area_thresh must be between 0 and 1. {area_thresh}"
        raise ValueError(msg)
    area_thresh = area_thresh * image_area
    correct_holes = mode == "holes"
    working_mask = (correct_holes ^ mask).astype(np.uint8)
    n_labels, regions, stats, _ = cv2.connectedComponentsWithStats(
        working_mask,
        connectivity=connectivity,
    )
    sizes = stats[:, -1][1:]  # Row 0 is background label
    small_regions = [i + 1 for i, s in enumerate(sizes) if s < area_thresh]
    if len(small_regions) == 0:
        return mask, False
    fill_labels = [0, *small_regions]
    if not correct_holes:
        fill_labels = [i for i in range(n_labels) if i not in fill_labels]
        # If every region is below threshold, keep largest
        if len(fill_labels) == 0:
            fill_labels = [int(np.argmax(sizes)) + 1]
    mask = np.isin(regions, fill_labels)
    return mask, True


@jaxtyped(typechecker=beartype)
def crop_from_mask(
    image: UInt8[np.ndarray, "h w c"],
    mask: Bool[np.ndarray, "h w"],
    margin: float = 0.0,
    *,
    normalized: bool = False,
    merge: bool = False,
    verbose: bool = True,
    closing: tuple[int, int] = (0, 0),
    opening: tuple[int, int] = (0, 0),
    area_threshold: float = 0.0,
    number_of_objects: int = -1,
) -> UInt8[np.ndarray, "h1 w1 c"]:
    """Crop an image based on a bounding box defined by a mask.

    This function takes an image and a mask as input, along with an optional
        margin value, and returns a cropped version
    of the image based on the bounding box defined by the mask.

    Args:
        image (np.ndarray): The original image to be cropped.
        mask (np.ndarray): The mask used to define the bounding box for
            cropping.
        margin (float | None): The margin around the mask bounding box.
            Defaults to 0.0.
        normalized (bool): Whether the mask is normalized. Defaults to False.
        merge (bool): Whether to merge overlapping bounding boxes. Defaults
            to False.
        verbose (bool): A flag for verbose output. Defaults to True.
        closing (Tuple[int, int]): The kernel size for morphological closing
            operation. Defaults to (0, 0).
        opening (Tuple[int, int]): The kernel size for morphological opening
            operation. Defaults to (0, 0).
        area_threshold (float): The area threshold for grouping regions.
            Defaults to 0.0.
        number_of_objects (int): The number of objects to keep in the mask.
            Defaults to -1.


    Returns:
        np.ndarray: The cropped version of the original image based on
            the bounding box defined by the mask.

    """
    return crop_from_bbox(
        image,
        mask2bbox(
            mask,
            margin,
            normalized=normalized,
            merge=merge,
            verbose=verbose,
            closing=closing,
            opening=opening,
            area_threshold=area_threshold,
            number_of_objects=number_of_objects,
        ),
        is_normalized=normalized,
    )


@jaxtyped(typechecker=beartype)
def mask_blend(
    image: UInt8[np.ndarray, "h w 3"],
    mask: UInt8[np.ndarray, "h w 3"] | Bool[np.ndarray, "h w"],
    alpha: float,
    *,
    with_bbox: bool = True,
    merge_bbox: bool = True,
) -> UInt8[np.ndarray, "h w 3"]:
    """Blend an image with a mask based on a given alpha value.

    Args:
        image (np.ndarray): The input image to be blended with the mask.
        mask (np.ndarray): The mask to be applied to the image.
        alpha (float): The blending factor, determining the degree of
            transparency for the mask.
        with_bbox (bool, optional): Flag to include bounding boxes in the
            output. Defaults to True.
        merge_bbox (bool, optional): Flag to merge bounding boxes in the
            output. Defaults to True.

    Returns:
        np.ndarray: The blended image resulting from the application of
            the mask on the input image.

    """
    is_mask_binary = mask.ndim == 2
    if not is_mask_binary:
        mixed = alpha * mask + (1 - alpha) * image
        blend = np.clip(mixed, 0, 255).astype(np.uint8)
    else:
        blend = image.copy()
        background = ~mask.astype(bool)
        blend[background] = image[background] * alpha
        blend = np.clip(blend, 0, 255).astype(np.uint8)
    if with_bbox:
        # draw bbox
        binary_mask = to_binary(mask) if not is_mask_binary else mask

        annotated = draw_bbox(
            blend,
            mask2bbox(
                binary_mask,
                margin=0.001,
                merge=merge_bbox,
                verbose=False,
                area_threshold=0.0,
            ),
        )
        return np.asarray(annotated)
    return blend


@jaxtyped(typechecker=beartype)
def mask_to_polygon(
    mask: Bool[np.ndarray, "h w"], *, min_area: float = 100.0
) -> list[list[tuple[int, int]]]:
    """Convert a boolean mask into a polygon.

    This function takes a boolean mask represented as a NumPy array and
        converts it into a polygon. The polygon is represented as a list of
        tuples where each tuple contains the x and y coordinates of a point
        on the polygon.

    Args:
        mask (Bool[np.ndarray, "h w"]): The boolean mask to convert.
        min_area (float): The minimum area of the polygon to return.

    Returns:
        list[list[tuple[int, int]]]: A list of polygons, where each polygon is a list of (x, y) coordinates.

    """
    # Find contours in the binary mask
    contours, _ = cv2.findContours(
        (mask * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    # Find the contour with the largest area
    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < min_area:
        return []

    all_valid_polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        # Extract the vertices of the contour
        _polygon = contour.reshape(-1, 2).tolist()
        polygon = [tuple(i) for i in _polygon]
        all_valid_polygons.append(polygon)
    return all_valid_polygons


def polygon_to_mask(
    polygons: list[list[tuple[int, int]]],
    image_shape: tuple[int, int],
) -> Bool[np.ndarray, "h w"]:
    """Render polygon vertices into a filled binary mask.

    Args:
        polygons: List of polygons, each a list of `(x, y)` integer points.
        image_shape: `(height, width)` of the output mask.

    Returns:
        Bool mask, `True` inside any polygon.

    """
    mask = np.zeros(image_shape, dtype=np.uint8)
    for polygon in polygons:
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], color=(255,))
    return mask.astype(bool)


def refine_masks(
    masks_pt: Bool[torch.Tensor, "b 1 h w"],
    min_area: float = 100.0,
) -> Bool[torch.Tensor, "b 1 h w"]:
    """Refine input masks by converting them to polygons and back to masks.

    This function takes a binary mask as input, converts it to a set of polygons,
    and then converts these polygons back to a binary mask. This process can help
    to smooth the mask and remove small holes or inconsistencies.

    Args:
        mask (np.ndarray): A binary mask to be refined. This should be a 2D
            numpy array where 1s represent the mask and 0s represent the
            background.

    Returns:
        np.ndarray: The refined mask, in the same format as the input mask.

    """
    refined_mask = torch.zeros_like(masks_pt)
    for idx, mask in enumerate(masks_pt):
        shape = mask.shape[-2:]
        polygon = mask_to_polygon(
            tensor2numpy(mask[None], output_type=bool), min_area=min_area
        )
        mask = polygon_to_mask(polygon, shape)
        refined_mask[idx] = numpy2tensor(mask)[0]

    return refined_mask


@jaxtyped(typechecker=beartype)
def align_masks(
    base: Bool[torch.Tensor, "n h w"],
    anchors: Bool[torch.Tensor, "o m h w"],
    /,
) -> tuple[Bool[torch.Tensor, "o m h w"], Int64[torch.Tensor, "o m"]]:
    """Align anchor masks based on the intersection over union (IOU) matrix.

        with the base mask.

    Args:
        base (torch.Tensor): A Boolean tensor representing the base mask.
                             It has a shape of 'n h w', where 'n' is the
            number of base masks,
                             'h' is the height of the masks, and 'w' is the
            width of the masks.
        anchors (torch.Tensor): A Boolean tensor representing the anchor
            masks.
                                It has a shape of 'o m h w', where 'o' is
            the number of objects,
                                'm' is the number of anchor masks per
            object, 'h' is the height of the masks,
                                and 'w' is the width of the masks.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing two elements:
            - aligned_indexes (torch.Tensor): A Boolean tensor representing
            the aligned anchor masks.
                                               It has a shape of 'o m h w'.
            - indexes (torch.Tensor): An Int64 tensor containing the indexes
            of the closest masks in the base
                                      for each anchor mask. It has a shape
            of 'o m'.

    """
    # all masks correspond to the same image.
    aligned_indexes = anchors.clone()
    indexes = torch.zeros((anchors.size(0), anchors.size(1))).long()
    for i in range(anchors.size(0)):
        iou_matrix: Float[torch.Tensor, "m m"] = mask_iou(
            base[None],
            anchors[i][None],
            just_intersection=True,
        )
        closest_indices = torch.argmax(iou_matrix, dim=0)
        # check indices are different values, otherwise it would mean different anchor bboxes are close to the same base one
        if len(closest_indices.unique()) != closest_indices.size(0):
            msg = f"masks in anchor {anchors[i]} point to the same mask in {base}. Check ids {closest_indices}."
            raise ValueError(
                msg,
            )
        if closest_indices.tolist() != list(range(closest_indices.size(0))):
            logger.debug(
                f"[orange1]Aligning mask applied here! {closest_indices.tolist()} for anchors {i}[/orange1]",
            )
        # replace with new indices
        indexes[i] = closest_indices
        aligned_indexes[i] = aligned_indexes[i][closest_indices]
    return aligned_indexes, indexes


@overload
def mask_iou(
    mask1: Bool[np.ndarray, "m n h w"],
    mask2: Bool[np.ndarray, "m n h w"],
    /,
    *,
    just_intersection: bool = False,
) -> Float[np.ndarray, "n n"]: ...


@overload
def mask_iou(
    mask1: Bool[torch.Tensor, "m n h w"],
    mask2: Bool[torch.Tensor, "m n h w"],
    /,
    *,
    just_intersection: bool = False,
) -> Float[torch.Tensor, "n n"]: ...


@jaxtyped(typechecker=beartype)
def mask_iou(
    mask1: Bool[np.ndarray | torch.Tensor, "m n h w"],
    mask2: Bool[np.ndarray | torch.Tensor, "m n h w"],
    /,
    *,
    just_intersection: bool = False,
) -> Float[np.ndarray | torch.Tensor, "n n"]:
    """Compute pairwise overlap with mask2 rows and mask1 columns.

    For stacks of masks, matrix multiplication avoids a temporary
    (n, n, h, w) array. Float32 counts are exact through 2**24 pixels.
    Keep the boolean reduction for larger images and small stacks.
    """
    if mask1.shape != mask2.shape:
        msg = f"mask1 and mask2 must have the same shape. {mask1.shape} and {mask2.shape}"
        raise ValueError(msg)
    batches, count, height, width = mask1.shape
    pixels = height * width
    pairwise = batches == 1 and count >= 8 and pixels <= 2**24
    if isinstance(mask1, torch.Tensor) and isinstance(mask2, torch.Tensor):
        if (
            pairwise
            and mask1.device.type in {"cpu", "cuda"}
            and torch.get_float32_matmul_precision() == "highest"
        ):
            with torch.autocast(device_type=mask1.device.type, enabled=False):
                left = mask1.reshape(count, pixels).float()
                right = mask2.reshape(count, pixels).float()
                product = right @ left.T
            if just_intersection:
                return product
            overlap = product.long()
            total = right.sum(1).long()[:, None] + left.sum(1).long() - overlap
        else:
            other = mask2.transpose(0, 1)
            overlap = torch.logical_and(mask1, other).sum(dim=(2, 3))
            if just_intersection:
                return overlap.float()
            total = torch.logical_or(mask1, other).sum(dim=(2, 3))
        return overlap / total.clamp_min(1)
    if isinstance(mask1, np.ndarray) and isinstance(mask2, np.ndarray):
        if pairwise:
            a = mask1.reshape(count, pixels).astype(np.float32)
            b = mask2.reshape(count, pixels).astype(np.float32)
            counts = b @ a.T
            if just_intersection:
                return counts
            intersection = counts.astype(np.int64)
            union = (
                b.sum(1, dtype=np.int64)[:, None]
                + a.sum(1, dtype=np.int64)
                - intersection
            )
        else:
            transposed = mask2.transpose(1, 0, 2, 3)
            intersection = np.logical_and(mask1, transposed).sum(axis=(2, 3))
            if just_intersection:
                return intersection.astype(np.float32)
            union = np.logical_or(mask1, transposed).sum(axis=(2, 3))
        return intersection / np.maximum(union, 1)
    msg = "mask1 and mask2 type must be the same"
    raise TypeError(msg)


@jaxtyped(typechecker=beartype)
def mask_intersection(
    mask1: Bool[np.ndarray, "h w"],
    mask2: Bool[np.ndarray, "h w"],
    target: Bool[np.ndarray, "h w"] | None = None,
) -> float | None:
    """Calculate the Intersection over Union (IoU) of two boolean masks.

    Args:
        mask1 (np.array): A boolean numpy array representing the first mask.
        mask2 (np.array): A boolean numpy array representing the second
            mask.
        target (np.array | None): A boolean numpy array representing the
            target mask. Defaults to None.

    Returns:
        float: The IoU value as a float, or 0.0 if the intersection is
            empty. If the target mask is provided, it calculates the IoU
            based on the target mask.

    """
    # Calculate intersection between two masks
    if mask1.shape != mask2.shape:
        msg = f"mask1 and mask2 must have the same shape. {mask1.shape} and {mask2.shape}"
        raise ValueError(
            msg,
        )
    intersection = np.logical_and(mask1, mask2).sum()
    if intersection == 0:
        return 0.0
    if target is None:
        target_sum = min(mask2.sum(), mask1.sum())
    else:
        target_sum = target.sum()
    return intersection / target_sum


@jaxtyped(typechecker=beartype)
def contour_from_mask(
    mask: Image.Image | Bool[np.ndarray, "h w"],
) -> list[np.ndarray]:
    """Extract the contours from a given image mask.

    This function takes in an image mask or a boolean NumPy array and
        returns a list of contours found in the mask.

    Args:
        mask (Union[Image.Image, np.array]): Either an Image.Image object or
            a boolean NumPy array representing the mask.

    Returns:
        List[np.array]: A list of NumPy arrays containing the contours found
            in the mask.

    """
    if isinstance(mask, Image.Image):
        mask = np.asarray(mask.convert("L"))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = mask.astype(bool) * 255.0
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    return list(contours)
