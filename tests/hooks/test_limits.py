"""Exercise the hook against temporary Git indexes."""

from pathlib import Path
from subprocess import run
from sys import executable

import pytest

HOOK = Path(__file__).resolve().parents[2] / "scripts/hooks/check_limits.py"


@pytest.mark.parametrize(
    ("files", "lines", "expected"),
    [(10, 1000, 0), (11, 1000, 1), (10, 1001, 1)],
)
def test_only_staged_source_counts_toward_limits(
    tmp_path: Path, files: int, lines: int, expected: int
) -> None:
    run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    folder = tmp_path / "with spaces"
    folder.mkdir()
    for index in range(files - 1):
        (folder / f"script{index}.sh").touch()
    source = folder / "types.pyi"
    source.write_text("\n".join(["x: int"] * lines))
    (folder / "README.md").touch()
    run(["git", "add", "."], cwd=tmp_path, check=True)
    source.write_text("x: int\n")
    (folder / "unstaged.py").touch()
    result = run(
        [executable, str(HOOK)], cwd=tmp_path, check=False, capture_output=True
    )
    assert result.returncode == expected, result.stderr
    if expected:
        assert b"with spaces" in result.stdout + result.stderr
