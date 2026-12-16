"""Wayland clipboard adapters for Hushfin dictation mode."""

from __future__ import annotations

from hushfin.clipboard.wayland import (
    ClipboardAdapter,
    ClipboardCopyResult,
    ClipboardError,
    DryRunClipboard,
    WaylandClipboard,
    is_notify_send_available,
    is_wl_copy_available,
)

__all__ = [
    "ClipboardAdapter",
    "ClipboardCopyResult",
    "ClipboardError",
    "DryRunClipboard",
    "WaylandClipboard",
    "is_notify_send_available",
    "is_wl_copy_available",
]
