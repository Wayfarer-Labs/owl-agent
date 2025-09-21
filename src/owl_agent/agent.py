"""Simplified agent using direct Gemini SDK."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from typing import List, Optional

import cv2
from google import genai
from google.genai import types

from .memory import AgentMemoryStore as MemoryStore, AgentMemoryEntry
from .sampler import FrameWindow
from .schemas import (
    AgentConfig,
    AgentDecision,
    AgentState,
    CaptionWindow,
    PromptUpdate,
    WMPromptSlice,
)

DEFAULT_MAX_VIDEO_FPS = 5.0  # Reduced from 20 for 4x faster processing
GEMINI_MODEL_NAME = "models/gemini-2.5-flash-lite"


def _get_max_video_fps() -> float:
    raw = os.getenv("OWL_MAX_VIDEO_FPS")
    if not raw:
        return DEFAULT_MAX_VIDEO_FPS
    try:
        value = float(raw)
    except ValueError:
        warnings.warn(
            f"OWL_MAX_VIDEO_FPS is not a float; using default {DEFAULT_MAX_VIDEO_FPS} FPS.",
            RuntimeWarning,
        )
        return DEFAULT_MAX_VIDEO_FPS
    if value <= 0:
        warnings.warn(
            f"OWL_MAX_VIDEO_FPS must be > 0; using default {DEFAULT_MAX_VIDEO_FPS} FPS.",
            RuntimeWarning,
        )
        return DEFAULT_MAX_VIDEO_FPS
    return value


def _get_clip_seconds() -> float | None:
    raw = os.getenv("OWL_WINDOW_CLIP_SECONDS")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        warnings.warn("OWL_WINDOW_CLIP_SECONDS is not a float; ignoring.", RuntimeWarning)
        return None


def _merge_prompt(base: WMPromptSlice, update: PromptUpdate) -> WMPromptSlice:
    data = base.model_dump()
    for field in ("events", "hud", "player", "world", "style"):
        new_value = getattr(update, field)
        if new_value is not None:
            data[field] = new_value
    return WMPromptSlice(**data)


def _window_video_bytes(
    window: FrameWindow,
    clip_seconds: float | None,
) -> tuple[bytes, float, float, float, int, int]:
    """Encode a subset of the window frames into a short MP4 clip."""

    if not window.samples:
        raise ValueError("FrameWindow has no samples")

    samples = window.samples
    start_ts = samples[0].timestamp_s
    if clip_seconds is not None:
        cutoff = start_ts + clip_seconds
        filtered = [sample for sample in samples if sample.timestamp_s <= cutoff]
        if not filtered:
            filtered = [samples[0]]
        samples = filtered

    first = samples[0]
    last = samples[-1]
    duration = max(last.timestamp_s - first.timestamp_s, 1e-3)
    fps = max(1.0, (len(samples) - 1) / duration) if len(samples) > 1 else 1.0

    # Cap FPS at the configured maximum for Gemini
    max_fps = _get_max_video_fps()
    if fps > max_fps:
        # Downsample frames to achieve target FPS
        target_frame_interval = duration / ((duration * max_fps) + 1)
        downsampled = [samples[0]]
        last_included_ts = samples[0].timestamp_s

        for sample in samples[1:]:
            if sample.timestamp_s >= last_included_ts + target_frame_interval:
                downsampled.append(sample)
                last_included_ts = sample.timestamp_s

        # Always include the last frame if not already included
        if len(downsampled) == 0 or downsampled[-1] != samples[-1]:
            downsampled.append(samples[-1])

        samples = downsampled
        fps = min(fps, max_fps)

    height, width = first.image.shape[:2]

    # Resize to 240p for faster processing (240p = 426x240 for 16:9, but we'll maintain aspect ratio)
    target_height = 240
    scale_factor = target_height / height
    target_width = int(width * scale_factor)
    # Ensure width is even for video encoding
    if target_width % 2 != 0:
        target_width += 1

    # Use avc1 codec which works better with OpenCV
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (target_width, target_height))
        if not writer.isOpened():  # pragma: no cover
            # Try alternative H.264 codec
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(tmp_path, fourcc, fps, (target_width, target_height))
        if not writer.isOpened():  # pragma: no cover
            # Final fallback to mp4v
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tmp_path, fourcc, fps, (target_width, target_height))
        if not writer.isOpened():  # pragma: no cover
            raise RuntimeError("Failed to open VideoWriter for window clip")
        for sample in samples:
            # Resize frame to 360p
            resized_frame = cv2.resize(sample.image, (target_width, target_height), interpolation=cv2.INTER_AREA)
            writer.write(resized_frame)
        writer.release()

    # Read the video file
    with open(tmp_path, "rb") as f:
        video_bytes = f.read()

    # Clean up temp file
    os.unlink(tmp_path)

    return video_bytes, fps, first.timestamp_s, last.timestamp_s, first.frame_index, last.frame_index


class OfflineAgent:
    """Agent that processes frame windows offline using Gemini."""

    def __init__(
        self,
        designer_prompt: str,
        initial_prompt: WMPromptSlice | None = None,
        config: AgentConfig | None = None,
    ):
        self.designer_prompt = designer_prompt
        self.state = AgentState(
            config=config or AgentConfig(),
            designer_prompt=designer_prompt,
            current_wm_prompt=initial_prompt or WMPromptSlice(),
            memory=[],
            last_update_at=None,
        )
        self.memory_store = MemoryStore()

        # Initialize Gemini client
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set")

        self.client = genai.Client(api_key=api_key)

    @classmethod
    def create(
        cls,
        designer_prompt: str,
        initial_prompt: WMPromptSlice | None = None,
        config: AgentConfig | None = None,
    ) -> OfflineAgent:
        return cls(designer_prompt, initial_prompt, config)

    def process_window(
        self,
        window: FrameWindow,
        caption: CaptionWindow,
        *,
        clip_window: FrameWindow | None = None,
    ) -> AgentDecision:
        """Process a frame window and caption through Gemini."""

        self.state.memory = self.memory_store.entries()

        try:
            decision = self._run_gemini(clip_window or window, caption)
        except Exception as exc:
            error_msg = "Gemini API call failed"
            error_str = str(exc)

            # Check if it's an FPS-related error
            if "fps" in error_str.lower() and "threshold" in error_str.lower():
                error_msg = f"Video FPS exceeds Gemini threshold. Check OWL_MAX_VIDEO_FPS setting.\nError: {exc}"
            elif hasattr(exc, 'response'):
                # Include response details if available
                error_msg += f"\nStatus: {getattr(exc.response, 'status_code', 'N/A')}"
                error_msg += f"\nResponse: {getattr(exc.response, 'text', str(exc))}"
            else:
                error_msg += f"\nError: {exc}"

            # Get additional context if available
            if hasattr(exc, '__dict__'):
                error_msg += f"\nDetails: {exc.__dict__}"

            raise RuntimeError(error_msg) from exc

        self._apply_policy(decision, caption)

        if decision.prompt_update is not None:
            self.state.current_wm_prompt = _merge_prompt(
                self.state.current_wm_prompt,
                decision.prompt_update,
            )
            self.state.last_update_at = datetime.now(timezone.utc)
        if decision.memory_append is not None:
            self.memory_store.add(decision.memory_append)
            self.state.memory = self.memory_store.entries()

        return decision

    def _run_gemini(self, clip_window: FrameWindow, caption: CaptionWindow) -> AgentDecision:
        """Run Gemini to get agent decision."""

        memory_summary = self.memory_store.recent_summary()
        clip_seconds = _get_clip_seconds()
        video_bytes, fps, clip_start, clip_end, start_frame, end_frame = _window_video_bytes(
            clip_window,
            clip_seconds,
        )

        # Debug logging (disabled for now)
        # video_size_mb = len(video_bytes) / (1024 * 1024)
        # print(f"Debug: Video clip size: {video_size_mb:.2f} MB, FPS: {fps:.2f}, Duration: {clip_end - clip_start:.2f}s")

        # Build the text prompt
        text_prompt = self._build_text_prompt(caption, memory_summary, clip_start, clip_end)

        # System instruction for the agent
        system_instruction = """You are an AI agent controlling a dynamic world model for a game narrative.
You receive video clips and caption descriptions, then decide:
1. Whether to update the world model prompt
2. Whether to add important events to memory

Return a JSON object with this structure:
{
    "prompt_update": {
        "events": "new events description or null",
        "hud": "new HUD description or null",
        "player": "new player state or null",
        "world": "new world state or null",
        "style": "new style description or null"
    },
    "memory_append": {
        "summary": "important event summary or null",
        "related_events": ["list of related events"],
        "tags": ["event", "world", etc.],
        "importance": 0.0 to 1.0
    },
    "reasoning_trace": "explanation of your decision"
}

Only include fields that need updating. Set to null if no change needed."""

        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL_NAME,
                contents=[
                    types.Part(
                        inline_data=types.Blob(
                            data=video_bytes,
                            mime_type="video/mp4"
                        )
                    ),
                    types.Part(text=text_prompt)
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=0.3,
                )
            )

            # Parse the response
            result = json.loads(response.text)

            # Convert to AgentDecision
            prompt_update = None
            if result.get("prompt_update"):
                update_data = result["prompt_update"]
                if any(v is not None for v in update_data.values()):
                    prompt_update = PromptUpdate(**update_data)

            memory_append = None
            if result.get("memory_append") and result["memory_append"].get("summary"):
                mem_data = result["memory_append"]
                memory_append = AgentMemoryEntry(
                    timestamp=datetime.now(timezone.utc),
                    summary=mem_data["summary"],
                    related_events=mem_data.get("related_events", []),
                    tags=mem_data.get("tags", []),
                    importance=mem_data.get("importance", 0.5),
                )

            return AgentDecision(
                timestamp=datetime.now(timezone.utc),
                prompt_update=prompt_update,
                memory_append=memory_append,
                reasoning_trace=result.get("reasoning_trace", ""),
            )

        except json.JSONDecodeError as e:
            warnings.warn(f"Failed to parse Gemini response as JSON: {e}")
            # Return empty decision on parse failure
            return AgentDecision(
                timestamp=datetime.now(timezone.utc),
                reasoning_trace=f"JSON parse error: {e}",
            )

    def _build_text_prompt(
        self,
        caption: CaptionWindow,
        memory_summary: str,
        clip_start: float,
        clip_end: float,
    ) -> str:
        """Build the text prompt for Gemini."""

        lines = [
            f"Designer Prompt: {self.designer_prompt}",
            f"Video Clip: {clip_start:.1f}s to {clip_end:.1f}s",
            "",
            "Current World Model State:",
            f"- Events: {self.state.current_wm_prompt.events or 'None'}",
            f"- HUD: {self.state.current_wm_prompt.hud or 'None'}",
            f"- Player: {self.state.current_wm_prompt.player or 'None'}",
            f"- World: {self.state.current_wm_prompt.world or 'None'}",
            f"- Style: {self.state.current_wm_prompt.style or 'None'}",
            "",
            "Video Caption Analysis:",
            f"- Events: {caption.prompt_slices.events or 'None'}",
            f"- HUD: {caption.prompt_slices.hud or 'None'}",
            f"- Player: {caption.prompt_slices.player or 'None'}",
            f"- World: {caption.prompt_slices.world or 'None'}",
            f"- Style: {caption.prompt_slices.style or 'None'}",
        ]

        if memory_summary:
            lines.extend(["", "Recent Memory:", memory_summary])

        lines.extend([
            "",
            "Based on this video and caption, decide what updates are needed to the world model."
        ])

        return "\n".join(lines)

    def _apply_policy(self, decision: AgentDecision, caption: CaptionWindow) -> None:
        """Apply additional policy constraints to the decision."""

        now = datetime.now(timezone.utc)
        if decision.prompt_update is not None:
            if not self.state.config.allow_style_updates:
                decision.prompt_update.style = None
            if decision.prompt_update.is_noop():
                decision.prompt_update = None

        if decision.prompt_update is not None and self.state.last_update_at is not None:
            elapsed = (now - self.state.last_update_at).total_seconds()
            if elapsed < self.state.config.min_update_interval_seconds:
                decision.prompt_update = None
                extra = "; Prompt throttled by min_update_interval"
                decision.reasoning_trace = (decision.reasoning_trace or "") + extra

        if decision.memory_append is not None and getattr(decision.memory_append, "timestamp", None) is None:
            decision.memory_append.timestamp = now


__all__ = ["OfflineAgent"]