"""Exercise the hook against temporary Git indexes."""

from pathlib import Path
from sys import executable

import pytest
from klogr.path import path_mkdir, path_write_text
from numpy.testing import assert_, assert_equal
from pre_commit.util import cmd_output_b

HOOK = Path(__file__).resolve().parents[2] / "scripts/hooks/check_limits.py"


@pytest.mark.parametrize(
    ("files", "lines", "expected"),
    [(10, 1000, 0), (11, 1000, 1), (10, 1001, 1)],
)
def test_only_staged_source_counts_toward_limits(
    tmp_path: Path, files: int, lines: int, expected: int
) -> None:
    """Count files and lines in the index even when the worktree differs."""
    cmd_output_b("git", "init", "--quiet", cwd=tmp_path)
    folder = tmp_path / "with spaces"
    path_mkdir(folder)
    for index in range(files - 1):
        path_write_text(folder / f"script{index}.sh", "")
    source = folder / "types.pyi"
    path_write_text(source, "\n".join(["x: int"] * lines))
    path_write_text(folder / "README.md", "")
    cmd_output_b("git", "add", ".", cwd=tmp_path)
    path_write_text(source, "x: int\n")
    path_write_text(folder / "unstaged.py", "")
    status, stdout, stderr = cmd_output_b(
        executable, str(HOOK), cwd=tmp_path, check=False
    )
    output = stdout + (stderr or b"")
    assert_equal(status, expected, err_msg=output.decode())
    if expected:
        assert_(b"with spaces" in output)
