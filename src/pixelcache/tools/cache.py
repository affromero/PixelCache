import functools
import os
import random
import string
import sys
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, TypeVar, cast

import jaxtyping
from beartype import beartype

_P = ParamSpec("_P")
_R = TypeVar("_R")

DISABLE_LRU_CACHE = os.getenv("DISABLE_LRU_CACHE", "False") == "True"
DISABLE_JAXTYPING = os.getenv("DISABLE_JAXTYPING", "False") == "True"


def lru_cache(
    maxsize: int | None = 128,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Keep the wrapped signature whether or not caching is enabled."""

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        if DISABLE_LRU_CACHE:
            return func
        cached = functools.lru_cache(maxsize=maxsize, typed=True)(func)
        return cast("Callable[_P, _R]", cached)

    return decorator


def jaxtyped(
    typechecker: Callable[..., object] = beartype,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Check shapes and types unless runtime checking is disabled."""

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        if DISABLE_JAXTYPING:
            return func
        return jaxtyping.jaxtyped(typechecker=typechecker)(func)

    return decorator


def get_cache_dir() -> Path:
    """Locate a platform-appropriate cache directory for flit to use.

    This function identifies the appropriate cache directory for the
        specified platform and app. It does not ensure
    that the cache directory exists.

    Args:
        platform (str): The platform for which the cache directory is to be
            located.
        app (str): The application for which the cache directory is to be
            located.
        flit (bool | None): A flag indicating if flit is to be used.
            Defaults to None.

    Returns:
        str: The path of the located cache directory.

    """
    # Linux, Unix, AIX, etc.
    if os.name == "posix" and sys.platform != "darwin":
        # use ~/.cache if empty OR not set
        xdg = os.environ.get("XDG_CACHE_HOME", None) or Path.expanduser(
            Path("~/.cache"),
        )
        cache_dir = Path(xdg)

    # Mac OS
    elif sys.platform == "darwin":
        cache_dir = Path(Path.expanduser(Path("~")), "Library/Caches")

    # Windows
    else:
        local = os.environ.get("LOCALAPPDATA", None) or Path.expanduser(
            Path("~\\AppData\\Local"),
        )
        cache_dir = Path(local)

    return cache_dir


@jaxtyped(typechecker=beartype)
def sha256sum(filename: str) -> str:
    """Calculate the SHA-256 hash of a file and return the first 8 characters.

    This function takes a filename as an argument, calculates the SHA-256
        hash of the file, and returns the first 8 characters of the hash.

    Args:
        filename (str): A string representing the name of the file for which
            the SHA-256 hash needs to be calculated.

    Returns:
        str: A string containing the first 8 characters of the SHA-256 hash
            of the file.

    """
    from sha256sum import sha256sum as _sha256sum

    return _sha256sum(filename)[:8]


@jaxtyped(typechecker=beartype)
def pseudo_hash(idx: int, length: int = 6) -> str:
    """Generate a pseudo-random hash based on the given index and length.

    Args:
        idx (int): The index used to seed the random number generator.
        length (int, optional): The length of the hash to be generated.
            Defaults to 6.

    Returns:
        str: A string representing the pseudo-random hash generated based on
            the given index and length.

    """
    random.seed(idx)
    return "".join(random.choice(string.ascii_letters) for _ in range(length))  # noqa: S311
