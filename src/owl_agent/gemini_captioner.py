"""Gemini-based caption generation for video frame windows using google-genai SDK."""

from __future__ import annotations

import os
import tempfile
import warnings
from typing import Optional
import json

import cv2
import numpy as np
from google import genai
from google.genai import types

from .agent import _get_max_video_fps, DEFAULT_MAX_VIDEO_FPS
from .sampler import FrameWindow
from .schemas import WMPromptSlice


def _prepare_video_for_gemini(window: FrameWindow) -> tuple[bytes, float]:
    """Prepare a video clip from frame window, ensuring FPS compliance for Gemini."""

    if not window.samples:
        raise ValueError("FrameWindow has no samples")

    samples = window.samples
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
        if not writer.isOpened():
            # Try alternative H.264 codec
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(tmp_path, fourcc, fps, (target_width, target_height))
        if not writer.isOpened():
            # Final fallback to mp4v
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tmp_path, fourcc, fps, (target_width, target_height))
        if not writer.isOpened():
            raise RuntimeError("Failed to open VideoWriter for caption video")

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

    return video_bytes, fps


def gemini_caption_generator(window: FrameWindow) -> WMPromptSlice:
    """Generate captions using Gemini 2.0 Flash multimodal model via google-genai SDK."""

    # Try GEMINI_API_KEY first, fall back to GOOGLE_API_KEY for compatibility
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set; cannot use Gemini captioner")

    try:
        # Prepare video with proper FPS
        video_bytes, fps = _prepare_video_for_gemini(window)

        # Initialize the client
        client = genai.Client(api_key=api_key)

        # Create system instruction
        system_instruction = """You are analyzing gameplay footage to generate descriptive captions.
Your task is to identify and describe what's happening in the video across these categories:
- hud: User interface elements, menus, health bars, minimaps, score displays
- style: Visual aesthetics, color palette, lighting, artistic direction
- events: Actions, movements, interactions happening in the scene
- player: Player character actions, status, equipment, position
- world: Environment, setting, landmarks, NPCs, objects in the scene

Respond with a JSON object with these exact fields (use null for any field you cannot determine):
{
    "hud": "description or null",
    "style": "description or null",
    "events": "description or null",
    "player": "description or null",
    "world": "description or null"
}"""

        indices = window.frame_indices()
        prompt = f"""Analyze this gameplay footage and provide detailed captions for each category.
Frame range: {indices[0]} to {indices[-1]}
Duration: {window.samples[-1].timestamp_s - window.samples[0].timestamp_s:.2f} seconds

Focus on:
1. HUD elements visible in the interface
2. The visual style and atmosphere
3. Key events or actions occurring
4. Player character state and actions
5. World environment and context

Provide concise but informative descriptions. Return ONLY the JSON object, no other text."""

        # Debug logging (disabled)
        # video_size_mb = len(video_bytes) / (1024 * 1024)
        # print(f"Debug: Sending video to Gemini - Size: {video_size_mb:.2f} MB, FPS: {fps:.2f}")

        # Generate content using the direct SDK
        response = client.models.generate_content(
            model="models/gemini-2.5-flash-lite",
            contents=[
                types.Part(
                    inline_data=types.Blob(
                        data=video_bytes,
                        mime_type="video/mp4"
                    )
                ),
                types.Part(text=prompt)
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.1,
            )
        )

        # Parse the response
        try:
            result_text = response.text.strip()
            # Remove any markdown code blocks if present
            if result_text.startswith("```json"):
                result_text = result_text[7:]
            if result_text.startswith("```"):
                result_text = result_text[3:]
            if result_text.endswith("```"):
                result_text = result_text[:-3]

            result = json.loads(result_text.strip())
        except json.JSONDecodeError as e:
            warnings.warn(f"Failed to parse Gemini response as JSON: {e}\nResponse: {response.text}")
            # Return empty slices on parse failure
            return WMPromptSlice()

        # Convert to WMPromptSlice
        return WMPromptSlice(
            hud=result.get("hud"),
            style=result.get("style"),
            events=result.get("events"),
            player=result.get("player"),
            world=result.get("world")
        )

    except Exception as exc:
        error_msg = f"Gemini captioner failed: {exc}"
        if hasattr(exc, '__dict__'):
            error_msg += f"\nDetails: {exc.__dict__}"
        raise RuntimeError(error_msg) from exc