"""Measure one video batch per iteration, including VAE preparation."""

import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import tyro
from klogr import get_logger
from torch.utils.data import DataLoader

from pixelcache import (
    BucketBatchSampler,
    ImageSize,
    VideoDataset,
    VideoSample,
    prepare_vae_batch,
)


def benchmark(
    path: Path,
    *,
    start_frames: tuple[int, ...] = (0,),
    frames: int = 49,
    width: int = 640,
    height: int = 384,
    fps: float = 16.0,
    decoder_threads: int = 1,
    iterations: int = 5,
    cache_dir: Path | None = None,
    mmap_cache: bool = False,
    single: bool = False,
    mps: bool = False,
    compact: bool = False,
    half: bool = False,
) -> None:
    """Time fixed windows from a local constant-rate video on Linux or macOS.

    Each start frame adds one sample to the batch. Compact mode loads uint8
    without masks. Half mode prepares float16 inputs instead of float32.
    Pass a cache directory to measure repeated reads after one warmup.
    Use single with one window to skip stacking. MPS includes transfer
    and waits for GPU completion on each iteration.
    """
    if iterations < 1:
        msg = "iterations must be positive"
        raise ValueError(msg)
    samples = [VideoSample(path=path, start_frame=i) for i in start_frames]
    if single and len(samples) != 1:
        msg = "single requires exactly one start frame"
        raise ValueError(msg)
    if mps and not torch.backends.mps.is_available():
        msg = "MPS is unavailable"
        raise RuntimeError(msg)
    clips = VideoDataset(
        samples,
        [ImageSize(height=height, width=width)],
        clip_length=frames,
        target_fps=fps,
        cache_dir=cache_dir,
        mmap_cache=mmap_cache,
        decoder_threads=decoder_threads,
        output_dtype=torch.uint8 if compact else torch.float32,
        include_mask=not compact,
    )
    if single:
        loader = DataLoader(clips, batch_size=None)
    else:
        sampler = BucketBatchSampler(
            clips, batch_size=len(samples), shuffle=False
        )
        loader = DataLoader(clips, batch_sampler=sampler)
    times = []
    description = ""
    for step in range(iterations + 1):
        start = perf_counter()
        batch = next(iter(loader))
        pixels = batch["video"]
        if single:
            pixels = pixels.unsqueeze(0)
        loaded = perf_counter()
        inputs = prepare_vae_batch(
            pixels.to("mps") if mps else pixels,
            temporal_factor=4,
            spatial_factor=16,
            dtype=torch.float16 if half else torch.float32,
        )
        if mps:
            torch.mps.synchronize()
        end = perf_counter()
        if step:
            times.append((loaded - start, end - loaded, end - start))
        else:
            size = inputs.nbytes + batch["video"].nbytes
            if "mask" in batch:
                size += batch["mask"].nbytes
            description = (
                f"{tuple(inputs.shape)} {inputs.dtype} on {inputs.device}, "
                f"RGB, masks and VAE inputs {size / 2**20:.1f} MiB"
            )
        del batch, pixels, inputs
    load, prepare, total = (
        1000 * median(column) for column in zip(*times, strict=True)
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (2**20 if sys.platform == "darwin" else 1024)
    logger = get_logger()
    logger.info(description)
    logger.info(
        f"Medians over {iterations} batches in ms, load {load:.1f}, "
        f"prepare {prepare:.1f}, total {total:.1f}. Peak RSS {peak_mib:.0f} MiB"
    )


if __name__ == "__main__":
    tyro.cli(benchmark)
