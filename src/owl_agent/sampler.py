"""Video sampling utilities for offline processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence

import cv2
import numpy as np


@dataclass
class FrameSample:
    """Represents a single sampled frame."""

    frame_index: int
    timestamp_s: float
    image: np.ndarray  # BGR format as returned by OpenCV


@dataclass
class FrameWindow:
    """A temporally ordered collection of sampled frames."""

    samples: List[FrameSample]

    def as_numpy_stack(self) -> np.ndarray:
        """Return frames stacked along axis=0 (copy)."""

        return np.stack([sample.image for sample in self.samples], axis=0)

    def frame_indices(self) -> List[int]:
        return [sample.frame_index for sample in self.samples]

    @property
    def start_timestamp(self) -> float:
        return self.samples[0].timestamp_s if self.samples else 0.0

    @property
    def end_timestamp(self) -> float:
        return self.samples[-1].timestamp_s if self.samples else 0.0

    @property
    def span_seconds(self) -> float:
        return self.end_timestamp - self.start_timestamp


class VideoFrameSampler:
    """Loads a video and provides stride-based sampling windows."""

    def __init__(self, video_path: Path | str) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(self.video_path)
        self._frames: List[FrameSample] = []
        self._load_frames()

    def _load_frames(self) -> None:
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frame_index = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms and timestamp_ms > 0:
                    timestamp = float(timestamp_ms) / 1000.0
                else:
                    timestamp = frame_index / fps
                self._frames.append(FrameSample(frame_index=frame_index, timestamp_s=timestamp, image=frame))
                frame_index += 1
        finally:
            capture.release()

    @property
    def total_frames(self) -> int:
        return len(self._frames)

    def iter_windows(
        self,
        window_size: int = 5,
        frame_stride: int = 30,
        step: int | None = None,
        step_seconds: float | None = None,
    ) -> Iterator[FrameWindow]:
        """Yield windows of frames sampled with a given stride.

        Args:
            window_size: number of frames per window (e.g., 5).
            frame_stride: frame gap between samples inside a window.
            step: how many frames to advance between successive windows. Overrides
                `step_seconds` when provided. Defaults to `frame_stride`.
            step_seconds: optional temporal spacing (seconds) between successive
                windows.
        """

        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if frame_stride <= 0:
            raise ValueError("frame_stride must be positive")
        total = self.total_frames
        if total == 0:
            return
        min_anchor = window_size * frame_stride
        if min_anchor >= total:
            return

        if step is not None:
            anchors = range(min_anchor, total, step)
        elif step_seconds is not None:
            if step_seconds <= 0:
                raise ValueError("step_seconds must be positive")
            anchors = self._anchor_indices_by_time(
                min_anchor=min_anchor,
                window_size=window_size,
                frame_stride=frame_stride,
                step_seconds=step_seconds,
            )
        else:
            anchors = range(min_anchor, total, frame_stride)

        for anchor in anchors:
            indices = [anchor - i * frame_stride for i in range(window_size)]
            if min(indices) < 0:
                continue
            samples = [self._frames[idx] for idx in sorted(indices)]
            yield FrameWindow(samples=samples)

    def _anchor_indices_by_time(
        self,
        *,
        min_anchor: int,
        window_size: int,
        frame_stride: int,
        step_seconds: float,
    ) -> List[int]:
        anchors: List[int] = []
        total = self.total_frames
        anchor = min_anchor
        anchors.append(anchor)
        last_time = self._frames[anchor].timestamp_s

        for idx in range(anchor + 1, total):
            current_time = self._frames[idx].timestamp_s
            if current_time - last_time >= step_seconds:
                if idx - (window_size - 1) * frame_stride < 0:
                    continue
                anchors.append(idx)
                last_time = current_time

        return anchors

    def get_frame(self, index: int) -> FrameSample:
        return self._frames[index]

    def frames_subset(self, indices: Sequence[int]) -> FrameWindow:
        samples = [self._frames[idx] for idx in indices]
        return FrameWindow(samples=samples)

    def contiguous_windows(self, window_seconds: float) -> Iterator[FrameWindow]:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not self._frames:
            return
        start_index = 0
        total = len(self._frames)
        while start_index < total:
            end_index = start_index
            start_ts = self._frames[start_index].timestamp_s
            while end_index + 1 < total and (self._frames[end_index + 1].timestamp_s - start_ts) <= window_seconds:
                end_index += 1
            yield FrameWindow(samples=self._frames[start_index : end_index + 1])
            start_index = end_index + 1


__all__ = ["VideoFrameSampler", "FrameSample", "FrameWindow"]
