"""Smoke tests: every public symbol is importable and constructible."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from klogr.path import path_exists, path_read_text

import pixelcache
import pixelcache.ml
from pixelcache import HashableImage
from pixelcache.examples import visuals

if TYPE_CHECKING:
    from types import ModuleType

    import numpy as np
    import torch
    from jaxtyping import Float, UInt8
    from PIL import Image


@pytest.mark.parametrize("package", [pixelcache, pixelcache.ml])
def test_stubs_cover_all_public_exports(package: ModuleType) -> None:
    assert package.__file__ is not None
    root = Path(package.__file__).parent
    stub = ast.parse(path_read_text(root / "__init__.pyi"))
    exported = {
        alias.name
        for node in stub.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname == alias.name
    }
    exported.update(
        node.name for node in stub.body if isinstance(node, ast.FunctionDef)
    )
    (declared,) = (
        ast.literal_eval(node.value)
        for node in stub.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "__all__"
    )
    assert exported == set(declared) == set(package.__all__)
    for name in exported:
        assert getattr(package, name) is getattr(pixelcache, name)


def test_package_includes_typing_marker() -> None:
    assert pixelcache.__file__ is not None
    assert path_exists(Path(pixelcache.__file__).parent / "py.typed")


def test_examples_load_bundled_assets_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    visuals.main()
    for name in ("transformations.png", "mask_workflow.png"):
        image = HashableImage(tmp_path / name)
        assert image.is_rgb()
        assert image.size().width > 0
        assert image.size().height > 0


def test_construct_from_numpy(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    img = HashableImage(mid_rgb_np.copy())
    # Lazy ctor must not materialize a temp file.
    assert img._image_str is None
    assert img.mode == "numpy"


def test_construct_from_pil(mid_rgb_pil: Image.Image) -> None:
    img = HashableImage(mid_rgb_pil)
    assert img._image_str is None
    assert img.mode == "pil"


def test_construct_from_tensor(
    mid_rgb_tensor: Float[torch.Tensor, "1 3 256 256"],
) -> None:
    img = HashableImage(mid_rgb_tensor)
    assert img._image_str is None
    assert img.mode == "torch"


def test_construct_from_path(mid_rgb_path: str) -> None:
    img = HashableImage(mid_rgb_path)
    # Path inputs DO record the source string.
    assert img._image_str == mid_rgb_path


def test_pixelcache_main_module_is_gone() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("pixelcache.main")
