"""Wayland clipboard adapters for Hushfin dictation mode."""

from __future__ import annotations

from hushfin.clipboard.paste import (
    AtspiDictationPaster,
    DictationPaster,
    DryRunDictationPaster,
    PasteResult,
    PasteStatus,
    PinnedPasteTarget,
    PinResult,
    PortalCtrlVBackend,
    TargetClassification,
    TargetSnapshot,
    classify_paste_target,
    probe_dictate_paste_capabilities,
    targets_match,
)
from hushfin.clipboard.portal import (
    PortalEnrollmentResult,
    PortalPasteStatus,
    PortalTokenStore,
    PortalTokenStoreError,
    RemoteDesktopPortalBackend,
)
from hushfin.clipboard.wayland import (
    PLAIN_UTF8_MIME_TYPE,
    ClipboardAdapter,
    ClipboardCopyResult,
    ClipboardError,
    ClipboardOwnershipHandle,
    DryRunClipboard,
    WaylandClipboard,
    is_notify_send_available,
    is_wl_copy_available,
)

__all__ = [
    "AtspiDictationPaster",
    "ClipboardAdapter",
    "ClipboardCopyResult",
    "ClipboardError",
    "ClipboardOwnershipHandle",
    "DictationPaster",
    "DryRunClipboard",
    "DryRunDictationPaster",
    "PLAIN_UTF8_MIME_TYPE",
    "PasteResult",
    "PasteStatus",
    "PinResult",
    "PinnedPasteTarget",
    "PortalCtrlVBackend",
    "PortalEnrollmentResult",
    "PortalPasteStatus",
    "PortalTokenStore",
    "PortalTokenStoreError",
    "RemoteDesktopPortalBackend",
    "TargetClassification",
    "TargetSnapshot",
    "WaylandClipboard",
    "classify_paste_target",
    "is_notify_send_available",
    "is_wl_copy_available",
    "probe_dictate_paste_capabilities",
    "targets_match",
]
