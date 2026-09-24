"""Shared fixtures and integration test configuration.

Integration tests read real cruise data from the test-data directory:

* ``$TEST_DATA_DIR`` if set, otherwise
* ``<repo>/test_data`` (resolved from this file, so it does not depend on the
  current working directory).

The data is not committed (it is large and gitignored). Fetch the publicly
downloadable part with ``scripts/fetch-test-data.sh``; see
``test_data/sources.md`` for provenance. Tests whose files are missing are
skipped with a message naming the missing file, rather than failing.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_DATA_DIR = REPO_ROOT / "test_data"
FETCH_HINT = (
    "run scripts/fetch-test-data.sh (or point TEST_DATA_DIR at a populated "
    "copy); see test_data/sources.md"
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "integration: requires real cast data in TEST_DATA_DIR"
    )


def _test_data_root() -> Path:
    env = os.environ.get("TEST_DATA_DIR")
    return Path(env).expanduser() if env else DEFAULT_TEST_DATA_DIR


def _skip_missing(path: Path, what: str = "test data") -> None:
    if not path.exists():
        pytest.skip(f"{what} not found: {path} -- {FETCH_HINT}")


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Root test-data directory ($TEST_DATA_DIR or <repo>/test_data)."""
    path = _test_data_root()
    _skip_missing(path, "test data directory")
    return path


@pytest.fixture(scope="session")
def require_data(test_data_dir: Path) -> Callable[[str], Path]:
    """Return ``f(relpath) -> Path`` that skips the test if the file is absent."""

    def _require(relpath: str) -> Path:
        p = test_data_dir / relpath
        _skip_missing(p)
        return p

    return _require
