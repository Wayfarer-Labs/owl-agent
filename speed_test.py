#!/usr/bin/env python
"""Speed test to measure processing performance."""

from dotenv import load_dotenv
load_dotenv()

import sys
import time
from pathlib import Path
sys.path.insert(0, 'src')

from owl_agent.runner import run_offline_session, OfflinePipelineConfig
from owl_agent.schemas import AgentConfig

def test_config(contiguous_seconds, description):
    """Test a specific configuration."""
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"Window size: {contiguous_seconds}s, FPS: 5 (via env)")
    print(f"{'='*60}")

    config = OfflinePipelineConfig(contiguous_seconds=contiguous_seconds)
    agent_config = AgentConfig(max_memory_entries=10)

    # Process just first 60 seconds
    from owl_agent.sampler import VideoFrameSampler
    from owl_agent.captioner import Captioner
    from owl_agent.agent import OfflineAgent

    video_path = Path("data/2025-09-13 21-15-39.mp4")
    sampler = VideoFrameSampler(video_path)
    captioner = Captioner()
    agent = OfflineAgent.create(
        designer_prompt="zombie horror game",
        config=agent_config,
    )

    # Calculate how many windows for 60 seconds
    windows_needed = int(60 / contiguous_seconds)
    windows = list(sampler.contiguous_windows(contiguous_seconds))[:windows_needed]

    print(f"Processing {len(windows)} windows to cover ~60 seconds of video...")

    start_time = time.time()

    for i, window in enumerate(windows):
        window_start = time.time()

        # Caption
        caption = captioner.caption(window, sampler_config=f"{contiguous_seconds}s")
        caption_time = time.time() - window_start

        # Agent decision
        decision = agent.process_window(window, caption, clip_window=window)
        total_window_time = time.time() - window_start

        print(f"  Window {i+1}: Caption {caption_time:.1f}s, Total {total_window_time:.1f}s")

        # Show first event for validation
        if i == 0 and caption.prompt_slices.events:
            print(f"    Sample event: {caption.prompt_slices.events[:80]}...")

    total_time = time.time() - start_time
    video_seconds = len(windows) * contiguous_seconds
    speed_factor = video_seconds / total_time

    print(f"\nResults:")
    print(f"  Processed {video_seconds}s of video in {total_time:.1f}s")
    print(f"  Speed: {speed_factor:.1f}x real-time")
    print(f"  Average per window: {total_time/len(windows):.1f}s")

    return speed_factor

if __name__ == "__main__":
    print("OWL Agent Speed Test")
    print("Target: 3-4x faster than real-time")

    # Test different configurations
    results = []

    # Test 1: Current config (10s windows)
    speed = test_config(10, "Baseline: 10-second windows")
    results.append(("10s windows", speed))

    # Test 2: Longer windows (20s)
    speed = test_config(20, "Optimized: 20-second windows")
    results.append(("20s windows", speed))

    # Test 3: Even longer (30s)
    speed = test_config(30, "Maximum: 30-second windows")
    results.append(("30s windows", speed))

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for config, speed in results:
        status = "✓" if speed >= 3.0 else "✗"
        print(f"{status} {config}: {speed:.1f}x real-time")