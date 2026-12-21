"""Enforce source size limits on the Git index, including renamed files."""

import os
from collections import Counter
from pathlib import Path

from klogr import get_logger
from pre_commit.util import cmd_output_b

MAX_LINES = 1000
MAX_FILES = 10
SOURCES = {".py", ".pyi", ".sh"}
logger = get_logger()


def main() -> int:
    """Check the exact contents staged for commit, including partial edits."""
    _, listing, _ = cmd_output_b("git", "ls-files", "-z")
    entries = listing.split(b"\0")
    directories: Counter[Path] = Counter()
    failed = False
    for entry in entries:
        path = Path(os.fsdecode(entry))
        if path.suffix not in SOURCES:
            continue
        directories[path.parent] += 1
        _, data, _ = cmd_output_b("git", "show", f":{path}")
        lines = len(data.splitlines())
        if lines > MAX_LINES:
            logger.error(f"{path} has {lines} lines. Limit is {MAX_LINES}.")
            failed = True

    for folder, count in directories.items():
        if count > MAX_FILES:
            logger.error(
                f"{folder} has {count} source files. Limit is {MAX_FILES}."
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
