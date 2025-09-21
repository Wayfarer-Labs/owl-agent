"""Entry point for running the offline OWL agent pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from owl_agent.runner import OfflinePipelineConfig, run_offline_session
from owl_agent.schemas import AgentConfig


def positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"Expected positive integer, got {value!r}")
    return ivalue


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the offline OWL agent against a video clip.")
    parser.add_argument("video", type=Path, help="Path to the input video (e.g., data/session.mp4)")
    parser.add_argument(
        "designer_prompt",
        type=str,
        help="Designer prompt that describes the desired world model narrative",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("offline_run.log"),
        help="Destination file for the detailed run log (default: offline_run.log)",
    )
    parser.add_argument(
        "--window-size",
        type=positive_int,
        default=5,
        help="Number of frames per sampling window (default: 5)",
    )
    parser.add_argument(
        "--frame-stride",
        type=positive_int,
        default=30,
        help="Frame gap between samples within a window (default: 30)",
    )
    parser.add_argument(
        "--step",
        type=positive_int,
        default=None,
        help="Frames to advance between windows (overrides --step-seconds)",
    )
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=10.0,
        help="Seconds between successive windows when --step is not provided (default: 10.0)",
    )
    parser.add_argument(
        "--contiguous-seconds",
        type=float,
        default=10.0,
        help="Length in seconds for contiguous video windows (default: 10.0)",
    )
    parser.add_argument(
        "--max-memory-entries",
        type=positive_int,
        default=50,
        help="Maximum number of rolling memory entries before summarisation (default: 50)",
    )
    parser.add_argument(
        "--min-update-interval",
        type=float,
        default=5.0,
        help="Minimum seconds between prompt updates (default: 5.0)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.6,
        help="Caption confidence required for fast fields to update (default: 0.6)",
    )
    parser.add_argument(
        "--disable-style-updates",
        action="store_true",
        help="Prevent the agent from modifying the style slice",
    )
    return parser


def format_run(decisions, captions) -> str:
    lines = []
    clip_setting = os.getenv("OWL_WINDOW_CLIP_SECONDS")

    for index, (caption, decision) in enumerate(zip(captions, decisions), start=1):
        lines.append(f"--- Window {index} ---")
        lines.append("Caption:")
        lines.append(caption.model_dump_json(indent=2))
        if caption.metadata.window_span_seconds is not None:
            lines.append(
                f"WindowSpanSeconds: {caption.metadata.window_span_seconds:.2f}"
            )
        if clip_setting:
            lines.append(f"ClipSecondsConfigured: {clip_setting}")
        lines.append("Decision:")
        lines.append(decision.model_dump_json(indent=2))
        lines.append("")
    summary = (
        f"Processed {len(captions)} windows; "
        f"prompt updates: {sum(1 for d in decisions if d.prompt_update is not None)}, "
        f"memory appends: {sum(1 for d in decisions if d.memory_append is not None)}"
    )
    lines.append(summary)
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.video.exists():
        parser.error(f"Video path {args.video} does not exist")

    agent_config = AgentConfig(
        max_memory_entries=args.max_memory_entries,
        min_update_interval_seconds=args.min_update_interval,
        confidence_threshold=args.confidence_threshold,
        allow_style_updates=not args.disable_style_updates,
    )

    pipeline_config = OfflinePipelineConfig(
        window_size=args.window_size,
        frame_stride=args.frame_stride,
        step=args.step,
        step_seconds=None if args.step is not None else args.step_seconds,
        contiguous_seconds=args.contiguous_seconds,
    )

    result = run_offline_session(
        video_path=args.video,
        designer_prompt=args.designer_prompt,
        agent_config=agent_config,
        pipeline_config=pipeline_config,
    )

    log_text = format_run(result.decisions, result.captions)
    args.output.write_text(log_text, encoding="utf-8")

    print(f"Offline run complete. Detailed log written to {args.output}")
    print(log_text.splitlines()[-1])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
