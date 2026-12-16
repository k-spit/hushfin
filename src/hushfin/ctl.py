"""Lightweight control client CLI (`hushfin-ctl stop|ping|status`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from hushfin import __version__
from hushfin.config import default_control_socket_path
from hushfin.control.socket import ControlSocketError, send_control_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hushfin-ctl",
        description=(
            "Send local emergency stop, ping, or status queries to a running Hushfin daemon."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hushfin-ctl {__version__}",
    )
    parser.add_argument(
        "command",
        choices=("stop", "ping", "status"),
        help="Control command to send over the user-private Unix domain socket.",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Override Unix domain socket path (default: $XDG_RUNTIME_DIR/hushfin/control.sock).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="Socket timeout in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    socket_path: Path = args.socket if args.socket is not None else default_control_socket_path()

    try:
        response = send_control_command(
            socket_path,
            args.command.upper(),
            timeout=args.timeout,
        )
    except ControlSocketError as exc:
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "command": args.command.upper(),
                        "detail": str(exc),
                    }
                )
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(asdict(response)))
    else:
        flush_str = (
            f" flush_ms={response.flush_latency_ms:.2f}"
            if response.flush_latency_ms is not None
            else ""
        )
        print(f"{response.command}: {response.detail} (state={response.state}{flush_str})")

    return 0 if response.ok else 1


if __name__ == "__main__":
    sys.exit(main())
