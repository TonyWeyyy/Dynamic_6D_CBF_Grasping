"""Backward-compatible facade for `dynamic_cbf.visualization.hud`."""

from .visualization.hud import LivePreviewWindow, render_preview_frame

__all__ = ["LivePreviewWindow", "render_preview_frame"]
