"""Decode and resize video clips with OpenCV's FFmpeg backend."""

import math
from collections.abc import Generator
from contextlib import ExitStack, closing
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
from beartype import beartype
from jaxtyping import Bool, UInt8, jaxtyped
from klogr.path import path_exists
from pydantic import BaseModel, ConfigDict

from pixelcache.ml.io import MASK_UINT8_THRESHOLD, resize_uint8_batch
from pixelcache.tools.image import ImageSize


class VideoMetadata(BaseModel):
    """Immutable probed video stream metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: ImageSize
    frame_count: int
    fps: float


def validate_decoder_threads(decoder_threads: int) -> None:
    """Reject invalid thread limits before indexing or reading cached clips."""
    if type(decoder_threads) is not int or decoder_threads < 1:
        msg = "decoder_threads must be a positive integer"
        raise ValueError(msg)
    if decoder_threads != 1 and not isinstance(
        getattr(cv2, "CAP_PROP_N_THREADS", None), int
    ):
        msg = "This OpenCV build lacks CAP_PROP_N_THREADS"
        raise RuntimeError(msg)


def _open_video_capture(
    path: Path, decoder_threads: int = 1
) -> cv2.VideoCapture:
    """Open a local video using FFmpeg with bounded decoder threads."""
    path_str = str(path)
    if not path_exists(path_str):
        msg = f"Video file does not exist: {path}"
        raise FileNotFoundError(msg)
    n_threads_prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    if isinstance(n_threads_prop, int):
        cap = cv2.VideoCapture(
            path_str,
            cv2.CAP_FFMPEG,
            [n_threads_prop, decoder_threads],
        )
    else:
        cap = cv2.VideoCapture(path_str, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        msg = f"Failed to open video with FFmpeg backend: {path}"
        raise RuntimeError(msg)
    return cap


def _seek_to_frame(
    cap: cv2.VideoCapture,
    start_frame: int,
    path: Path,
) -> None:
    """Seek once to `start_frame` and verify the reported frame position."""
    if start_frame == 0:
        return
    seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    if not seek_ok:
        msg = f"Failed to seek to frame {start_frame} in video: {path}"
        raise RuntimeError(msg)
    reported = cap.get(cv2.CAP_PROP_POS_FRAMES)
    if not math.isfinite(reported) or round(reported) != start_frame:
        msg = (
            f"Seek position mismatch in {path}: "
            f"requested frame {start_frame}, got {reported}"
        )
        raise RuntimeError(msg)


@jaxtyped(typechecker=beartype)
def _bgr(frame: object, path: Path) -> UInt8[np.ndarray, "h w 3"]:
    """Check OpenCV's default 8-bit color output."""
    if not isinstance(frame, np.ndarray):
        msg = f"Unexpected OpenCV frame type {type(frame)} in video: {path}"
        raise TypeError(msg)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        msg = f"Unexpected frame format {frame.shape} {frame.dtype} in {path}"
        raise ValueError(msg)
    return frame


def probe_video_metadata(path: Path) -> VideoMetadata:
    """Probe displayed size, frame count, and FPS from a local video."""
    cap = _open_video_capture(path)
    try:
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(raw_count) or round(raw_count) <= 0:
            msg = f"Invalid frame count ({raw_count}) in video: {path}"
            raise ValueError(msg)
        if not math.isfinite(raw_fps) or raw_fps <= 0.0:
            msg = f"Invalid FPS ({raw_fps}) in video: {path}"
            raise ValueError(msg)
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            msg = f"Failed to decode first frame from video: {path}"
            raise RuntimeError(msg)
        arr = _bgr(first_frame, path)
        if arr.ndim < 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            msg = f"Invalid decoded frame shape {arr.shape} in video: {path}"
            raise RuntimeError(msg)
        size = ImageSize(height=int(arr.shape[0]), width=int(arr.shape[1]))
        return VideoMetadata(
            size=size,
            frame_count=round(raw_count),
            fps=raw_fps,
        )
    finally:
        cap.release()


def _check_span_in_bounds(
    cap: cv2.VideoCapture,
    start_frame: int,
    span: int,
    path: Path,
) -> None:
    """Validate that `[start_frame, start_frame + span)` fits in the video."""
    raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if math.isfinite(raw_count) and round(raw_count) > 0:
        frame_count = round(raw_count)
        if start_frame + span > frame_count:
            msg = (
                f"Requested frame range [{start_frame}, "
                f"{start_frame + span - 1}] exceeds frame count "
                f"{frame_count} in video: {path}"
            )
            raise ValueError(msg)


@jaxtyped(typechecker=beartype)
def _frames(
    path: Path, indices: tuple[int, ...], decoder_threads: int
) -> Generator[UInt8[np.ndarray, "h w 3"], None, None]:
    """Seek once and only retrieve requested frames, including uneven strides."""
    cap = _open_video_capture(path, decoder_threads)
    try:
        _check_span_in_bounds(
            cap, indices[0], indices[-1] - indices[0] + 1, path
        )
        _seek_to_frame(cap, indices[0], path)
        cursor = indices[0]
        expected = None
        for index in indices:
            while cursor <= index:
                if not cap.grab():
                    msg = f"Short read at frame {cursor} in {path}"
                    raise RuntimeError(msg)
                cursor += 1
            ok, raw = cap.retrieve()
            if not ok:
                msg = f"Failed to decode frame {index} in {path}"
                raise RuntimeError(msg)
            frame = _bgr(raw, path)
            if expected is None:
                expected = frame.shape
            elif expected != frame.shape:
                msg = f"Frame size changed at frame {index} in {path}"
                raise RuntimeError(msg)
            yield frame
    finally:
        cap.release()


@jaxtyped(typechecker=beartype)
def decode_clip(
    path: Path,
    indices: tuple[int, ...],
    *,
    mask_path: Path | None = None,
    source_size: ImageSize | None = None,
    cover: ImageSize | None = None,
    chunk_bytes: int = 32 * 1024 * 1024,
    decoder_threads: int = 1,
) -> tuple[UInt8[np.ndarray, "t h w 3"], Bool[np.ndarray, "t h w"] | None]:
    """Seek once per stream and resize bounded chunks into the output clip.

    Keep at least one frame. When the source already fits, decode directly
    into the final buffer. Large downscales never retain a full source clip.
    """
    validate_decoder_threads(decoder_threads)
    if not indices:
        msg = "A clip must contain at least one frame"
        raise ValueError(msg)
    with ExitStack() as stack:
        frames = stack.enter_context(
            closing(_frames(path, indices, decoder_threads))
        )
        masks = (
            stack.enter_context(
                closing(_frames(mask_path, indices, decoder_threads))
            )
            if mask_path is not None
            else None
        )
        first = next(frames)
        height, width = first.shape[:2]
        if source_size is not None and (height, width) != (
            source_size.height,
            source_size.width,
        ):
            msg = f"Decoded size differs from indexed size for {path}"
            raise RuntimeError(msg)
        count = len(indices)
        target = cover or ImageSize(height=height, width=width)
        shape = (count, target.height, target.width)
        output = np.empty((*shape, 3), dtype=np.uint8)
        labels = np.empty(shape, dtype=np.bool_) if masks is not None else None
        direct = (height, width) == shape[1:]
        if direct:
            chunk, binary = output, labels
        else:
            frame_bytes = height * width * (4 if masks is not None else 3)
            capacity = min(count, max(1, chunk_bytes // frame_bytes))
            chunk = np.empty((capacity, height, width, 3), dtype=np.uint8)
            binary = (
                np.empty(chunk.shape[:3], dtype=np.bool_)
                if masks is not None
                else None
            )

        for pos, frame in enumerate(chain((first,), frames)):
            slot = pos % len(chunk)
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=chunk[slot])
            if masks is not None and binary is not None:
                mask = next(masks)
                if mask.shape != first.shape:
                    msg = f"Decoded mask size differs from video for {path}"
                    raise RuntimeError(msg)
                gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                np.greater_equal(gray, MASK_UINT8_THRESHOLD, out=binary[slot])
            used = slot + 1
            if direct or (used < len(chunk) and pos + 1 < count):
                continue
            part = slice(pos + 1 - used, pos + 1)
            rgb, resized_masks = resize_uint8_batch(
                chunk[:used],
                target,
                mask=None if binary is None else binary[:used],
            )
            output[part] = rgb
            if labels is not None and resized_masks is not None:
                labels[part] = resized_masks
    return output, labels
