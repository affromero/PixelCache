# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with pixelcache.

## What this is

PixelCache wraps NumPy arrays, PyTorch tensors and Pillow images in `HashableImage`. The library handles image I/O, lazy file creation, caching and transformations. Direct calls to Pillow and OpenCV belong inside the library.

## Conventions

| Rule                                                          | Pixelcache stance                                                                                                                                                                                                                                               |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cv2.imread` / `cv2.imwrite` / `Image.open` forbidden         | Allowed — pixelcache IS the wrapper                                                                                                                                                                                                                             |
| `from klogr.path import path_*` required                      | Required. `klogr` is a runtime dep of pixelcache; the `path_*` helpers are reachable and used. The `Path \| str` type annotation may still be imported (`from pathlib import Path`) but operations (`Path.exists`, `Path.open`, etc.) must go through `path_*`. |
| `from klogr import get_logger` instead of `print()`           | Required.                                                                                                                                                                                                                                                       |
| No `Any` / `dict[str, Any]` / `list[Any]`                     | Required. Use TypeVar / ParamSpec / Protocol / explicit unions.                                                                                                                                                                                                 |
| No `# noqa`, `# type: ignore`, `# fmt: off`, `# mypy: ignore` | Required — fix the underlying issue.                                                                                                                                                                                                                            |
| No `# TODO` / `# FIXME` / `# HACK` / `# XXX`                  | Required. Implement, remove, or ticket.                                                                                                                                                                                                                         |
| Inline `Literal[...]` (non-binary) forbidden                  | Required — define `class Foo(str, Enum)`.                                                                                                                                                                                                                       |
| Files ≤1000 lines                                             | Required.                                                                                                                                                                                                                                                       |
| `@dataclass` (stdlib) forbidden                               | Use `pydantic.dataclasses.dataclass` (already in use) or `pydantic.BaseModel`.                                                                                                                                                                                  |
| `__all__` only in `__init__.py`                               | Required.                                                                                                                                                                                                                                                       |
| Imports inside functions forbidden                            | Required (only documented circular-import exception allowed).                                                                                                                                                                                                   |
| Test sync mandatory                                           | Required — when modifying a source file with a test file, update the test in the same change.                                                                                                                                                                   |

## Build & test

```bash
uv sync

uv run pre-commit run --all-files
uv run pytest tests/
uv run ty check --error-on-warning
```

Each worktree needs its own virtual environment. The hooks limit each directory to 10 tracked Python, stub or shell files and each of those files to 1,000 lines.

## Public API surface

Single canonical import path:

```python
from pixelcache import HashableImage, HashableDict, HashableList, BoundingBox, ImageCrop, Points, ImageSize
```

Implementation modules live under `src/pixelcache/`. Import public types from `pixelcache`.

## Performance contracts

These are enforced via `tests/test_*_perf.py` with `pytest-benchmark`:

| Operation                                  | Budget                          |
| ------------------------------------------ | ------------------------------- |
| `HashableImage(numpy_array)` for 4MP image | \< 100 µs (must NOT touch disk) |
| `HashableImage(path).numpy()` for 4MP JPEG | \< 50 ms (single-decode)        |
| `hash(img)` for an already-hashed instance | \< 1 µs (cached)                |

The benchmark suite is the regression gate. Don't merge changes that move these budgets without a corresponding update.
