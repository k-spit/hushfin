"""Module entrypoint for `python -m hushfin`."""

from __future__ import annotations

import sys

from hushfin.cli import main

if __name__ == "__main__":
    sys.exit(main())
