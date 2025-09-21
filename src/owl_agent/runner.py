"""Offline runner that ties together sampler, captioner, and agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .agent import OfflineAgent
from .captioner import Captioner
from .sampler import VideoFrameSampler
from .schemas import AgentConfig, AgentDecision, CaptionWindow, WMPromptSlice


@dataclass
class OfflineRunResult:
    """Aggregated artefacts from an offline run."""

    decisions: List[AgentDecision]
    captions: List[CaptionWindow]


@dataclass
class OfflinePipelineConfig:
    """Configuration knobs for offline processing."""

    window_size: int = 5
    frame_stride: int = 30
    step: Optional[int] = None
    step_seconds: Optional[float] = 10.0
    contiguous_seconds: float = 10.0


def run_offline_session(
    video_path: Path | str,
    designer_prompt: str,
    *,
    initial_prompt: Optional[WMPromptSlice] = None,
    agent_config: Optional[AgentConfig] = None,
    pipeline_config: Optional[OfflinePipelineConfig] = None,
    captioner: Optional[Captioner] = None,
) -> OfflineRunResult:
    """Process a video file offline and return agent decisions."""

    video_path = Path(video_path)
    pipeline_config = pipeline_config or OfflinePipelineConfig()
    captioner = captioner or Captioner()

    sampler = VideoFrameSampler(video_path)

    agent = OfflineAgent.create(
        designer_prompt=designer_prompt,
        initial_prompt=initial_prompt,
        config=agent_config,
    )

    decisions: List[AgentDecision] = []
    captions: List[CaptionWindow] = []

    contiguous_seconds = pipeline_config.contiguous_seconds

    if contiguous_seconds is not None:
        sampler_config_str = f"contiguous_seconds={contiguous_seconds}"
        for window in sampler.contiguous_windows(contiguous_seconds):
            caption = captioner.caption(window, sampler_config=sampler_config_str)
            caption.metadata.window_span_seconds = window.span_seconds
            decision = agent.process_window(window, caption, clip_window=window)
            captions.append(caption)
            decisions.append(decision)
    else:
        if pipeline_config.step is not None:
            step_descriptor = str(pipeline_config.step)
        elif pipeline_config.step_seconds is not None:
            step_descriptor = f"{pipeline_config.step_seconds}s"
        else:
            step_descriptor = str(pipeline_config.frame_stride)

        sampler_config_str = (
            f"window_size={pipeline_config.window_size},"
            f"frame_stride={pipeline_config.frame_stride},"
            f"step={step_descriptor},"
            f"step_seconds={pipeline_config.step_seconds}"
        )

        for window in sampler.iter_windows(
            window_size=pipeline_config.window_size,
            frame_stride=pipeline_config.frame_stride,
            step=pipeline_config.step,
            step_seconds=pipeline_config.step_seconds,
        ):
            caption = captioner.caption(window, sampler_config="".join(sampler_config_str))
            decision = agent.process_window(window, caption)
            captions.append(caption)
            decisions.append(decision)

    return OfflineRunResult(decisions=decisions, captions=captions)


__all__ = [
    "OfflineRunResult",
    "OfflinePipelineConfig",
    "run_offline_session",
]
