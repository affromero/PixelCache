<div align="center">

# PixelCache

<img src="https://raw.githubusercontent.com/affromero/PixelCache/v0.1.0/pixelcache/assets/pixel_cache.png" width="100" height="100"/>

**Wrap a Pillow image, NumPy array or PyTorch tensor in `HashableImage` to use it as a cache key and convert it on demand.**

[Load images and video clips for training](#training-and-inference) with aspect ratio buckets, aligned masks and memory-mapped caching.

[![PyPI](https://img.shields.io/pypi/v/pixelcache)](https://pypi.org/project/pixelcache/)
[![Downloads](https://img.shields.io/pypi/dm/pixelcache)](https://pypi.org/project/pixelcache/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://pypi.org/project/pixelcache/)
[![Tests](https://img.shields.io/github/actions/workflow/status/affromero/PixelCache/tests.yml?label=tests)](https://github.com/affromero/PixelCache/actions/workflows/tests.yml)
[![Publish](https://img.shields.io/github/actions/workflow/status/affromero/PixelCache/publish.yml?label=publish)](https://github.com/affromero/PixelCache/actions/workflows/publish.yml)
[![License: MIT](https://img.shields.io/github/license/affromero/PixelCache)](https://github.com/affromero/PixelCache/blob/main/LICENSE.md)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230?logo=ruff)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/typing-mypy%20strict-blue)](http://mypy-lang.org/)
[![jaxtyping](https://img.shields.io/badge/shapes-jaxtyping-orange)](https://github.com/patrick-kidger/jaxtyping)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/)
[![Beartype](https://raw.githubusercontent.com/beartype/beartype-assets/main/badge/bear-ified.svg)](https://beartype.readthedocs.io)
[![Socket](https://img.shields.io/badge/Socket-protected-blueviolet?logo=socket.dev)](https://socket.dev)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/affromero/PixelCache/pulls)

</div>

```
                  ┌──────────────┐
   path / URL ──▶ │              │ ──▶ .pil()           PIL.Image
   bytes      ──▶ │ HashableImage│ ──▶ .numpy()         np.ndarray  (h w 3 | h w)
   ndarray    ──▶ │              │ ──▶ .tensor()        torch.Tensor (1 c h w)
   tensor     ──▶ │  (immutable) │ ──▶ .raw()           native type
   PIL.Image  ──▶ │              │ ──▶ hash(img)        xxhash content fingerprint
                  └──────────────┘
```

Every accessor returns an **independent copy** by default. Need the zero-copy view? Use the explicit `.numpy_view()`, `.tensor_view()`, `.pil_view()`, or `.raw_view()` — and never mutate them.

## What can you build with it?

PixelCache is the glue layer between PIL / NumPy / PyTorch image code that doesn't want to know which one it's holding. Some workflows it makes much simpler:

- **ML inference pipelines** — Hugging Face / diffusion / SAM-style models want torch tensors; preprocessing libs want NumPy; visualization wants PIL. Wrap once at the input boundary; convert at the call site without copying through `Image.fromarray` / `torch.from_numpy` glue.
- **Content-addressed caching** — `@functools.lru_cache` and `@cachetools.cached` need hashable keys. `hash(HashableImage(arr))` is a stable `xxhash` fingerprint of the pixel content, not `id()`, so the same image hits the cache regardless of which path / array / tensor it came in as.
- **Mask-driven crop / paste workflows** — `mask.mask2bbox()` → `image.crop_from_bbox(boxes)` → process → `cropped.uncrop_from_bbox(base, boxes)` lets you run heavy models on the relevant region only, then composite back.
- **Reproducible test fixtures** — feed the same image into `HashableImage` from any source (path, bytes, ndarray, tensor) and you'll get the same content hash. Useful for snapshot tests and regression suites.
- **Annotated debug grids** — `HashableImage.make_image_grid({"label": [img]})` stitches a labeled comparison sheet from a dict of HashableLists. One line. Saves to PNG/JPG.
- **EXIF-correct phone-photo loading** — `HashableImage("IMG_1234.HEIC")` decodes via `pillow-heif`, applies EXIF orientation, and gives you an RGB tensor or array. No more sideways portraits.
- **Bounding box arithmetic** — `BoundingBox(xmin, ymin, xmax, ymax, image_size=...)` carries normalized vs. pixel coords explicitly with `.xyxy` / `.xywh` / `.xyxyn` / `.xywhn`; arithmetic and equality compare by field, not just hash.
- **Hashable params for ML configs** — `HashableDict({"image": img, "prompt": "...", "seed": 42})` makes whole inference configurations content-hashable so you can cache by *what the call looks like*, not by argument identity.

## Visual examples

The same `HashableImage` instance can drive a whole pipeline — color, threshold, palette, geometric ops — without ever touching disk:

![Transformations grid](https://raw.githubusercontent.com/affromero/PixelCache/v0.1.0/pixelcache/assets/transformations.png)

```python
from pixelcache import HashableImage, ImageSize

img = HashableImage("photo.jpg").resize(ImageSize(height=256, width=256))

HashableImage.make_image_grid(
    {
        "original":      [img],
        "to_gray()":     [img.to_gray().to_rgb()],
        "to_binary(.5)": [img.to_gray().to_binary(0.5).to_rgb()],
        "apply_palette": [img.to_gray().apply_palette("viridis")],
        "equalize_hist": [img.equalize_hist().to_rgb()],
        "rotate(45)":    [img.rotate(45.0).resize(ImageSize(height=256, width=256))],
    },
    orientation="vertical",
    with_text=True,
).save("transformations.png")
```

Mask-driven workflows are one chain — derive a mask, blend it for debugging, crop the region of interest:

![Mask workflow](https://raw.githubusercontent.com/affromero/PixelCache/v0.1.0/pixelcache/assets/mask_workflow.png)

```python
import numpy as np
from pixelcache import HashableImage

img     = HashableImage("photo.jpg")
h, w    = img.size().height, img.size().width
mask_np = np.zeros((h, w), dtype=np.uint8)
mask_np[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255    # or any source: torch / PIL / detection model
mask    = HashableImage(mask_np).to_binary(0.5)
debug   = img.blend(mask.to_rgb(), alpha=0.45, with_bbox=False)
region  = img.crop_from_mask(mask)                          # send `region` to your model
```

Run `uv run python -m pixelcache.examples.visuals` to generate both PNGs in the current directory. See [the generator](src/pixelcache/examples/visuals.py).

## Installation

For image and video training, install from GitHub. This build includes the `py.typed` marker and type stubs for both `pixelcache` and `pixelcache.ml`.

```bash
uv add git+https://github.com/affromero/pixelcache.git
# or
pip install git+https://github.com/affromero/pixelcache.git
```

For image conversion and caching, install from PyPI with `uv add pixelcache` or `pip install pixelcache`. Version 0.1.4 predates the training APIs.

PixelCache requires Python 3.10 or later. See [`pyproject.toml`](https://github.com/affromero/PixelCache/blob/main/pyproject.toml) for the runtime dependencies.

## Training and inference

For image classification, segmentation or LoRA training, group samples by aspect ratio so each batch stacks without padding. PixelCache reads local files, converts images to RGB, and applies the same crop and flip to each image and its mask. The loader returns CPU tensors. Move each batch to the training device in the main process.

```python
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pixelcache import (
    BucketBatchSampler,
    ImageDataset,
    ImageSample,
    ImageSize,
    normalize_batch,
)


def main() -> None:
    samples = [
        ImageSample(
            path=Path("landscape.png"),
            mask_path=Path("mask.png"),
            caption="Sun over the mountains",
        ),
        ImageSample(path=Path("portrait.png"), caption="A pine tree"),
    ]
    dataset = ImageDataset(
        samples,
        [ImageSize(height=512, width=768), ImageSize(height=768, width=512)],
        cache_dir=Path(".training-cache"),
        deduplicate=True,
        seed=27,
        random_crop=True,
        flip_probability=0.5,
    )
    sampler = BucketBatchSampler(dataset, batch_size=4, seed=27)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        pin_memory=device.type == "cuda",
    )
    for epoch in range(2):
        sampler.set_epoch(epoch)
        for batch in batches:
            images = batch["image"].to(device, non_blocking=True)
            inputs = normalize_batch(images, [0.5] * 3, [0.5] * 3)
            print(inputs.shape, batch["caption"])


if __name__ == "__main__":
    main()
```

By default, each batch contains `image` (float32 BCHW in \[0, 1\]), `caption`, `mask` (boolean B1HW) and `has_mask`. An image without a mask gets an all-true mask. Call `set_epoch` before iterating to change the shuffle and augmentation reproducibly, including with persistent workers.

Caching is opt-in. A cache entry holds resized pixels and the mask before random crops and flips. Rebuild the dataset after changing source files. Deduplication keeps the first occurrence of each distinct combination of image bytes, mask bytes and caption.

For repeated reads on local storage, pass `cache_dir=...` and `mmap_cache=True` to `ImageDataset` or `VideoDataset`. The first read writes an uncompressed `.pcmap` file. Later reads check its key, length and checksum, then expose the pixels through a private memory mapping. Editing a tensor leaves the file unchanged. Existing `.npz` caches remain the default. Trying both formats uses disk space for both.

An uncropped, unflipped `torch.uint8` sample can share the mapped pixels until you release the tensor. Crops, flips and batching can allocate copies. Each read scans the full entry, so measure with your clip sizes and worker count. Only cache fixed video windows. Leave `cache_dir` unset for `random_start=True`. To clear entries, remove files after stopping the loader. Never truncate a live mapping.

On Linux and macOS with Python 3.10 through 3.12, each live mapping holds one file descriptor. Keep batches below the process limit and release old samples promptly. On Python 3.13 and later, the loader uses [`trackfd=False`](https://docs.python.org/3.13/library/mmap.html#mmap.mmap) on these platforms.

For inference on an existing batch, `resize_batch` stretches to the requested dimensions. `resize_crop_batch` preserves aspect ratio and center-crops. Both return a pair of images and optional masks. Floating-point images stay on the input device and keep their dtype and gradient history.

```python
import torch
from pixelcache import ImageSize, resize_crop_batch

images = torch.rand(4, 3, 320, 480)
masks = images[:, :1] > 0.5
target = ImageSize(height=256, width=256)
cropped, aligned = resize_crop_batch(images, target, masks)
```

### Smaller image batches

`ImageDataset` and `VideoDataset` both accept `output_dtype=torch.uint8` and `include_mask=False`. Eight 1024×1024 RGB images occupy 24 MiB as bytes. The default float32 images and masks occupy 104 MiB. If any sample has a mask, keep `include_mask=True` to load it alongside the byte images.

```python
import torch
from torch.utils.data import DataLoader
from pixelcache import ImageDataset, ImageSample, ImageSize, normalize_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = ImageDataset(
    [ImageSample(path="landscape.jpg", caption="Mountain lake")],
    [ImageSize(height=512, width=768)],
    output_dtype=torch.uint8,
    include_mask=False,
)
for batch in DataLoader(dataset, batch_size=8, pin_memory=device.type == "cuda"):
    pixels = batch["image"].to(device, non_blocking=True)
    inputs = normalize_batch(pixels, mean=[0.5] * 3, std=[0.5] * 3)
```

`normalize_batch` scales byte inputs to \[0, 1\] before applying the per-channel statistics. Pass the bytes directly. The result defaults to float32 for bytes and preserves the dtype of floating inputs. Set `dtype=torch.float16` or `dtype=torch.bfloat16` to normalize in the model's precision. Both datasets can reuse the same cached pixels across output types.

### Video diffusion and LoRA

`VideoDataset` selects the longest requested clip that fits after frame sampling. `BucketBatchSampler` groups clips by both length and resolution so PyTorch can stack them without padding. Each clip gets one crop and flip shared by every frame and its mask.

```python
from pathlib import Path

from torch.utils.data import DataLoader

from pixelcache import (
    BucketBatchSampler,
    ImageSize,
    VideoDataset,
    VideoSample,
    prepare_vae_batch,
)

clips = VideoDataset(
    [VideoSample(path=Path("clip.mp4"), caption="Clouds crossing a ridge")],
    [ImageSize(height=384, width=640), ImageSize(height=640, width=384)],
    clip_length=(49, 25, 9),
    target_fps=16.0,
    cache_dir=Path(".training-cache"),
)
sampler = BucketBatchSampler(clips, batch_size=2, seed=27)
loader = DataLoader(clips, batch_sampler=sampler)
for epoch in range(2):
    sampler.set_epoch(epoch)
    for batch in loader:
        inputs = prepare_vae_batch(
            batch["video"], temporal_factor=4, spatial_factor=16
        )
        print(inputs.shape, batch["frame_indices"], batch["caption"])
```

The loader returns float32 RGB in `[0, 1]` with axes `(batch, time, channels, height, width)`. `prepare_vae_batch` scales to `[-1, 1]`, moves channels before time and checks that the frame count minus one and the spatial dimensions divide by the requested factors. Match these to your checkpoint. The [CogVideoX LoRA example](https://github.com/huggingface/diffusers/blob/main/examples/cogvideo/train_cogvideox_lora.py) uses frame counts of the form `4n + 1`. The [LTX-2 trainer](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/docs/dataset-preparation.md) uses `8n + 1` and spatial multiples of 32. PixelCache caches resized pixels. Keep VAE latents and text embeddings in the trainer, where their model and precision are known.

- Use local constant-frame-rate video supported by OpenCV's FFmpeg backend. `target_fps` selects the nearest source frame without upsampling. Use `frame_stride` instead for integer steps. Inspect `source_fps`, `fps` and `frame_indices` to trace each clip. Audio and variable-rate timestamps are outside this loader.
- Set `VideoSample(path=Path("clip.mp4"), start_frame=24)` for a fixed window. Otherwise clips are centered. Use `random_start=True` without a disk cache to sample new windows across epochs. Optional mask videos must match size, frame count and frame rate. The boolean mask has shape `(B, T, 1, H, W)`.
- For manual distributed training, give the sampler the same seed and epoch on all ranks, with distinct `rank` values and a shared `world_size`. It repeats whole batches to equalize step counts. With `drop_last=True` it drops partial batches and any leftover steps. Skip manual sharding when the trainer already shards your loader.
- For inference, `read_clip(path, clip_length=9, frame_stride=2)` returns one TCHW clip. `resize_crop_video_batch` accepts floating BTCHW tensors and optional masks on the same device.

#### Reduce video memory and transfer time

Keep RGB pixels as `uint8` through loading and transfer. Each channel takes one byte instead of four. Move the batch to the VAE device before calling `prepare_vae_batch` so the floating-point copy is allocated there. For datasets without mask videos, `include_mask=False` skips the all-true mask and omits the `mask` key. The loader rejects this setting if any sample has a `mask_path`.

```python
import torch
from torch.utils.data import DataLoader
from pixelcache import ImageSize, VideoDataset, VideoSample, prepare_vae_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clips = VideoDataset(
    [VideoSample(path="clip.mp4")],
    [ImageSize(height=384, width=640)],
    clip_length=49,
    target_fps=16.0,
    output_dtype=torch.uint8,
    include_mask=False,
    decoder_threads=4,
)
loader = DataLoader(clips, batch_size=1, pin_memory=device.type == "cuda")
for batch in loader:
    pixels = batch["video"].to(device, non_blocking=True)
    inputs = prepare_vae_batch(pixels, temporal_factor=4, spatial_factor=16)
```

`prepare_vae_batch` maps bytes in `[0, 255]` to float32 in `[-1, 1]` and preserves the precision of floating inputs by default. Pass `dtype=torch.bfloat16` or `dtype=torch.float16` when the VAE supports it. For one 81-frame 1280×720 clip, RGB, mask and VAE tensors together take 1,780 MiB with the defaults, 1,068 MiB with unmasked byte input and float32 output, or 641 MiB with float16 output. These figures exclude decoder buffers, other queued batches and model memory.

Both `read_clip` and `VideoDataset` accept `output_dtype` and `decoder_threads`. Start with one decoder thread per stream when using multiple workers. Try two or four with a single worker. More threads use extra decoder buffers. Nondefault counts require OpenCV's FFmpeg thread control. With multiple workers, try `prefetch_factor=1` to limit queued batches.

Compare the same clip on Linux or macOS. Each run reports median batch times after warmup and peak process memory. Add `--half` for float16 VAE inputs. On a Mac with MPS, add `--mps` to include transfer and GPU synchronization in the preparation time.

```bash
uv run python -m pixelcache.examples.benchmark_video --path clip.mp4
uv run python -m pixelcache.examples.benchmark_video --path clip.mp4 --compact --decoder-threads 4
uv run python -m pixelcache.examples.benchmark_video --path clip.mp4 --compact --cache-dir .training-cache --single
uv run python -m pixelcache.examples.benchmark_video --path clip.mp4 --compact --cache-dir .training-cache --single --mmap-cache
```

For one clip per step, `--single` skips the copy that stacks samples into a batch. In your training loop, use `DataLoader(clips, batch_size=None, num_workers=0)` and pass `sample["video"].unsqueeze(0)` to the device. This keeps the batch dimension and leaves metadata such as the caption unbatched. The same pattern works for `sample["image"]`.

#### Reuse an open video decoder

For repeated reads from one file, pass an open [TorchCodec](https://github.com/meta-pytorch/torchcodec) `VideoDecoder` to `read_clip`. This keeps the index and decoder alive between windows. Install a TorchCodec build compatible with your PyTorch and FFmpeg versions. The example uses TorchCodec 1.0.

```python
import torch
from torchcodec.decoders import VideoDecoder
from pixelcache import read_clip

decoder = VideoDecoder("clip.mp4", device="cpu", num_ffmpeg_threads=4)
for start in (0, 32, 64):
    clip = read_clip(
        decoder, start_frame=start, clip_length=25, frame_stride=2,
        output_dtype=torch.uint8,
    )
```

Keep the decoder's default exact seeking, NCHW order and uint8 output. Set the device and thread count on the decoder. The clip stays on that device. If TorchCodec reports a CPU fallback, `read_clip` raises an error. File paths and `VideoDataset` still use OpenCV and require no TorchCodec installation.

On macOS, OpenCV's bundled FFmpeg and a separate Homebrew FFmpeg can both register the same AVFoundation classes. If macOS warns about duplicate classes, check the FFmpeg builds before using both decoders in production.

## Basic Usage

`HashableImage` accepts any of these input types:

| Input                                                                                 | Notes                                                                                                                    |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `str` / `pathlib.Path`                                                                | Local file or HTTP/HTTPS URL — decoded once via torchvision (fast path for JPEG/PNG) or PIL (everything else, plus HEIC) |
| `bytes`                                                                               | Decoded eagerly, doesn't retain the buffer                                                                               |
| `PIL.Image.Image`                                                                     | RGBA / P / CMYK / YCbCr / LAB inputs normalize to RGB                                                                    |
| `UInt8[np.ndarray, "h w 3"]` / `UInt8[np.ndarray, "h w"]` / `Bool[np.ndarray, "h w"]` | uint8 / bool numpy arrays                                                                                                |
| `Float[torch.Tensor, "1 c h w"]` / `Bool[torch.Tensor, "1 1 h w"]`                    | torch tensors in `[0, 1]`                                                                                                |

```python
import torch
from pixelcache import HashableImage

image = HashableImage(torch.rand(1, 3, 256, 256))
image_pil    = image.pil()              # PIL.Image — safe to mutate
image_np     = image.numpy()            # np.ndarray — safe to mutate
image_t      = image.tensor()           # torch.Tensor — safe to mutate
image_bool   = image.to_binary(0.5)     # → HashableImage in "1" mode

# Zero-copy escape hatches (read-only):
image_np_ro  = image.numpy_view()       # writeable=False
image_t_ro   = image.tensor_view()      # do not mutate
image_pil_ro = image.pil_view()         # do not mutate

# Cache key usage — hash is stable within a process:
cache: dict[HashableImage, str] = {}
cache[image] = "first-seen"
```

### Common transformations

```python
image.resize(ImageSize(height=128, width=128))   # bilinear by default
image.downsample(factor=2)                       # halves both dims
image.rotate(45.0)
image.to_gray()                                  # → "L" mode
image.to_rgb()                                   # → "RGB" mode
image.to_binary(threshold=0.5)                   # → "1" mode
image.equalize_hist()
image.center_pad(ImageSize(height=512, width=512), fill=255)
image.crop_from_bbox(bboxes)
image.save("/path/to/out.png")
```

## Usage Example 1 — Blending

Blending two images and saving an annotated comparison grid:

```python
from klogr import get_logger
from pixelcache import HashableDict, HashableImage, HashableList
from pixelcache.examples import DEMO_IMAGE

logger = get_logger()

image0 = "https://images.pexels.com/photos/28811907/pexels-photo-28811907/free-photo-of-majestic-elk-standing-in-forest-clearing.jpeg"
image1 = DEMO_IMAGE

images_hash = [HashableImage(image) for image in [image0, image1]]
for image in images_hash:
    logger.info(f"Image: {image} - Hash: {hash(image)}")
logger.info(f"Hash for list of images: {hash(HashableList(images_hash))}")

image_size = images_hash[1].size()
resized_images = [image.resize(image_size) for image in images_hash]

blended = resized_images[0].blend(resized_images[1], alpha=0.5, with_bbox=False)
blended_bin = resized_images[0].blend(
    resized_images[1].to_binary(0.5).invert_binary(),
    alpha=0.2,
    with_bbox=True,
)

output_debug = HashableDict({
    "image base":              HashableList([resized_images[0]]),
    "image reference":         HashableList([resized_images[1]]),
    "blended_image":           HashableList([blended]),
    "blended_image_binarized": HashableList([blended_bin]),
})
output = "pixel_cache_demo_blend.jpg"
HashableImage.make_image_grid(
    output_debug, orientation="horizontal", with_text=True,
).save(output)
logger.success(f"Output saved to: {output}")
```

![Blending demo output](src/pixelcache/assets/pixel_cache_demo_blend.jpg)

## Usage Example 2 — Mask → BBox → Crop / Uncrop

Pull a binary mask off a reference image, crop the reference by the mask, then place the crop back onto a base image using `mask2bbox`. Any chain that produces a `HashableImage` in binary `"1"` mode works as the mask input.

```python
from klogr import get_logger
from pixelcache import HashableDict, HashableImage, HashableList, ImageSize
from pixelcache.examples import DEMO_IMAGE

logger = get_logger()

image0 = "https://images.pexels.com/photos/18624700/pexels-photo-18624700/free-photo-of-a-vintage-typewriter.jpeg"
image1 = DEMO_IMAGE

images_hash = [HashableImage(image) for image in [image0, image1]]
image_size = images_hash[1].size()
resized_images = [image.resize(image_size) for image in images_hash]

increased_size_pad = ImageSize(
    width=image_size.width + 1000,
    height=image_size.height + 1000,
)
mask = (
    images_hash[1]
    .center_pad(increased_size_pad, fill=255)
    .resize(image_size)
    .to_gray()
    .to_binary(0.3)
)

cropped = resized_images[1].crop_from_mask(mask)
uncropped = cropped.uncrop_from_bbox(
    base=resized_images[0],
    bboxes=mask.mask2bbox(margin=0.0),
    resize=True,
)

output_debug = HashableDict({
    "image base":      HashableList([resized_images[0]]),
    "image reference": HashableList([resized_images[1]]),
    "cropped_image":   HashableList([cropped.resize(image_size)]),
    "uncropped_image": HashableList([uncropped]),
})
output = "pixel_cache_demo_cropUncrop.jpg"
HashableImage.make_image_grid(
    output_debug, orientation="horizontal", with_text=True,
).save(output)
logger.success(f"Output saved to: {output}")
```

![Crop / uncrop demo output](src/pixelcache/assets/pixel_cache_demo_cropUncrop.jpg)

> Run `uv run python -m pixelcache.examples.blend` or `uv run python -m pixelcache.examples.crop_uncrop`. Both save the result in the current directory.

## Project conventions

See [`AGENTS.md`](https://github.com/affromero/PixelCache/blob/main/AGENTS.md) for the project conventions. Use jaxtyping for array shapes and dtypes, `klogr.path` for file operations and immutable values where practical. Keep files within 1,000 lines and avoid `Any` and lint or type suppressions.

## Contributing

Run `uv sync` to install the package from `src/pixelcache/`. Install the Git hooks with `uv run pre-commit install --install-hooks`. Before opening a pull request, run `uv run pre-commit run --all-files` and `uv run pytest tests/`.

The hooks check Ruff, mypy and ty. A ty warning fails the check. Each directory can contain up to 10 tracked Python, stub and shell files combined. Each of those files can have up to 1,000 lines.

## License

MIT — see [`LICENSE.md`](LICENSE.md).

## You might also like

| Recent projects                                                       | What they do                                                                        |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| [**Sony Pi Camera**](https://github.com/affromero/sony-pi-camera)     | Control a Sony α7 III from a Raspberry Pi and schedule photos in a browser.         |
| [**repo-maintenance**](https://github.com/affromero/repo-maintenance) | Check for unused code and dependencies in Python, TypeScript and Rust projects.     |
| [**papernook**](https://github.com/affromero/papernook)               | Save papers from your browser, annotate PDFs and search your own library.           |
| [**octoview**](https://github.com/affromero/octoview)                 | Preview Gaussian splats, meshes, EXR images and notebooks on GitHub and in VS Code. |

| Popular projects                                                             | What they do                                                                          |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [**Flight Finder**](https://github.com/affromero/flight-finder)              | Track prices for flights, hotels and rental cars and get alerts when prices change.   |
| [**gitpane**](https://github.com/affromero/gitpane)                          | Track branches, worktrees and changes across repositories in the terminal or VS Code. |
| [**NTIRE 2022 Inpainting**](https://github.com/affromero/NTIRE22_Inpainting) | Compare image inpainting methods with the challenge masks and evaluation tools.       |
| [**Sotto**](https://github.com/affromero/Sotto)                              | Practice listening and speaking in a new language with lessons based on your notes.   |
| [**SMILE**](https://github.com/affromero/SMILE)                              | Edit image attributes and spatial layout together.                                    |
| [**kin3o**](https://github.com/affromero/kin3o)                              | Generate Lottie animations and dotLottie state machines from text in the terminal.    |

## What's new in 0.1.0

This is a near-complete rewrite of pixelcache. See [`CHANGELOG.md`](CHANGELOG.md) for the full breakdown.

![Hot-path speedups](https://raw.githubusercontent.com/affromero/PixelCache/v0.1.0/pixelcache/assets/perf_0_1_0.png)

| Operation                         | 0.0.x                                                  | 0.1.0                                                               |
| --------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------- |
| `HashableImage(numpy_array)` ctor | `~10 ms` (always wrote a temp PNG to disk)             | `<1 ms` (lazy — only writes on `get_filename()`)                    |
| `read_image(path)`                | Double-decode (EXIF check + actual decode)             | Single-decode (one PIL open or torchvision fast-path)               |
| `hash(img)` (cached)              | `~17 μs` (re-materialized full pixel bytes every call) | `~0.4 μs` (xxhash content fingerprint cached on the instance)       |
| `img.numpy()`                     | Returned the internal buffer (footgun)                 | Returns an independent copy — `numpy_view()` for explicit zero-copy |
| `HashableDict` / `HashableList`   | Mutable, with stale-hash hazards                       | Immutable; deep-copy mutable leaves; read-side leaf protection      |

Plus 12+ correctness bugs fixed (ImageCrop dims, Points axes, PIL-mode handling, `mask2bbox`, `bgr2rgb` torch path, `get_filename` fidelity, …) across 8 rounds of adversarial review.
