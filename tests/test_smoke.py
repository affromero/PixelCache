"""Smoke tests: every public symbol is importable and constructible."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from klogr.path import path_exists, path_read_text
from numpy.testing import assert_, assert_equal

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
    """Match the public stub names to the runtime imports."""
    if package.__file__ is None:
        msg = "Expected package.__file__ to be present"
        raise AssertionError(msg)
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
    assert_(exported == set(declared) == set(package.__all__))
    for name in exported:
        assert_(getattr(package, name) is getattr(pixelcache, name))


def test_package_includes_typing_marker() -> None:
    """Expose the PEP 561 marker to downstream type checkers."""
    if pixelcache.__file__ is None:
        msg = "Expected pixelcache.__file__ to be present"
        raise AssertionError(msg)
    assert_(path_exists(Path(pixelcache.__file__).parent / "py.typed"))


def test_examples_load_bundled_assets_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load packaged example images from an unrelated working directory."""
    monkeypatch.chdir(tmp_path)
    visuals.main()
    for name in ("transformations.png", "mask_workflow.png"):
        image = HashableImage(tmp_path / name)
        assert_(image.is_rgb())
        assert_(image.size().width > 0)
        assert_(image.size().height > 0)


@pytest.mark.usefixtures("empty_temp_dir")
def test_construct_from_numpy(
    mid_rgb_np: UInt8[np.ndarray, "256 256 3"],
) -> None:
    """Keep NumPy input in memory until a filename is requested."""
    img = HashableImage(mid_rgb_np.copy())
    assert_equal(img.mode, "numpy")


@pytest.mark.usefixtures("empty_temp_dir")
def test_construct_from_pil(mid_rgb_pil: Image.Image) -> None:
    """Retain Pillow storage without creating an image file."""
    img = HashableImage(mid_rgb_pil)
    assert_equal(img.mode, "pil")


@pytest.mark.usefixtures("empty_temp_dir")
def test_construct_from_tensor(
    mid_rgb_tensor: Float[torch.Tensor, "1 3 256 256"],
) -> None:
    """Retain tensor storage without creating an image file."""
    img = HashableImage(mid_rgb_tensor)
    assert_equal(img.mode, "torch")


def test_construct_from_path(mid_rgb_path: str) -> None:
    """Reuse the original path while the source is unchanged."""
    img = HashableImage(mid_rgb_path)
    # Path inputs DO record the source string.
    assert_equal(img.get_filename(), mid_rgb_path)


def test_pixelcache_main_module_is_gone() -> None:
    """Keep the retired main module out of the package."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("pixelcache.main")
