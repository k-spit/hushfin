"""Shared pytest fixtures for Hushfin tests."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def short_sock_dir() -> Iterator[Path]:
    """Provide a short temporary directory so Linux AF_UNIX paths stay well under 108 bytes."""
    base = "/tmp" if os.access("/tmp", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=base, prefix="hf-") as tmpdir:
        yield Path(tmpdir)
