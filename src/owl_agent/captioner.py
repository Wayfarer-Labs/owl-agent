"""Caption generation scaffolding for offline experimentation."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

import numpy as np

from .sampler import FrameWindow
from .schemas import CaptionMetadata, CaptionWindow, WMPromptSlice


CaptionGenerator = Callable[[FrameWindow], WMPromptSlice]


def _describe_colors(window: FrameWindow) -> str:
    stack = window.as_numpy_stack().astype(np.float32)
    mean_bgr = stack.mean(axis=(0, 1, 2))
    mean_rgb = mean_bgr[::-1]
    dominant = np.argmax(mean_rgb)
    palette = ["red", "green", "blue"]
    primary = palette[dominant]
    brightness = stack.mean()
    tone = "bright" if brightness > 128 else "dim"
    return f"{tone} scene with a predominance of {primary} hues"


def _describe_motion(window: FrameWindow) -> str:
    stack = window.as_numpy_stack().astype(np.float32)
    diffs = np.diff(stack, axis=0)
    motion_score = np.abs(diffs).mean()
    if motion_score < 5:
        return "Scene remains mostly static"
    if motion_score < 15:
        return "Minor motion across the window"
    return "Significant movement detected between frames"


def heuristic_caption_generator(window: FrameWindow) -> WMPromptSlice:
    """Generate placeholder captions using simple pixel heuristics."""

    indices = window.frame_indices()
    temporal_span = (indices[0], indices[-1])
    style = _describe_colors(window)
    events = _describe_motion(window)
    world = f"Frames {temporal_span[0]} to {temporal_span[1]} from offline capture"
    hud = "HUD elements not analysed in heuristic mode"
    return WMPromptSlice(
        hud=hud,
        style=style,
        events=events,
        player=None,
        world=world,
    )


@dataclass
class Captioner:
    """Wraps a generator callable to produce `CaptionWindow` objects."""

    generator: CaptionGenerator = None

    def __post_init__(self):
        if self.generator is None:
            # Try to use Gemini captioner if API key is available
            if os.getenv("GOOGLE_API_KEY"):
                try:
                    from .gemini_captioner import gemini_caption_generator
                    self.generator = gemini_caption_generator
                except Exception as exc:
                    warnings.warn(
                        f"Failed to initialize Gemini captioner: {exc}. Using heuristic.",
                        RuntimeWarning,
                    )
                    self.generator = heuristic_caption_generator
            else:
                warnings.warn(
                    "GOOGLE_API_KEY not set. Using heuristic caption generator. "
                    "Set GOOGLE_API_KEY to use Gemini for better captions.",
                    RuntimeWarning,
                )
                self.generator = heuristic_caption_generator

    def caption(self, window: FrameWindow, sampler_config: Optional[str] = None) -> CaptionWindow:
        slices = self.generator(window)
        span_seconds: float | None = None
        if window.samples:
            span_seconds = window.samples[-1].timestamp_s - window.samples[0].timestamp_s
        metadata = CaptionMetadata(
            frame_indices=window.frame_indices(),
            sampler_config=sampler_config,
            window_span_seconds=span_seconds,
        )
        captured_at = datetime.utcnow()
        return CaptionWindow(captured_at=captured_at, prompt_slices=slices, metadata=metadata)


__all__ = ["Captioner", "heuristic_caption_generator"]
