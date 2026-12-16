"""Lightweight control client CLI (`hushfin-ctl toggle|cancel|stop|ping|status`)."""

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
            "Send toggle, cancel, emergency stop, ping, or status commands to a running "
            "Hushfin daemon."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hushfin-ctl {__version__}",
    )
    parser.add_argument(
        "command",
        choices=("toggle", "cancel", "stop", "ping", "status"),
        help="Control command to send over the user-private Unix domain socket.",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default=None,
        help="Optional mode for `toggle`: `nexus` (default) or `dictate`.",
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


def _resolve_wire_command(parser: argparse.ArgumentParser, command: str, mode: str | None) -> str:
    if command == "toggle":
        normalized_mode = "nexus" if mode is None else mode.strip().lower()
        if normalized_mode not in ("nexus", "dictate"):
            parser.error(
                f"invalid toggle mode {mode!r}; expected 'nexus' or 'dictate'"
            )
        return f"TOGGLE {normalized_mode.upper()}"
    if mode is not None:
        parser.error(f"command {command!r} does not accept an extra mode argument ({mode!r})")
    return command.upper()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    wire_command = _resolve_wire_command(parser, args.command, args.mode)
    socket_path: Path = args.socket if args.socket is not None else default_control_socket_path()

    try:
        response = send_control_command(
            socket_path,
            wire_command,
            timeout=args.timeout,
        )
    except ControlSocketError as exc:
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "command": wire_command,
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
