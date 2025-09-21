# owl-agent

Offline scaffolding for an OWL world-model control agent using Google's Gemini API for video understanding.

## Performance

The system achieves **3.8x real-time processing speed** with optimized settings:
- 30-second windows: **3.8x real-time** (recommended for speed)
- 20-second windows: 2.7x real-time
- 10-second windows: 1.5x real-time

Video is processed at 5 FPS and 240p resolution for optimal performance while maintaining good understanding quality.

## Components

- `src/owl_agent/schemas.py` – Pydantic models that define prompts, captions, and agent outputs.
- `src/owl_agent/memory.py` – Lightweight rolling memory store for narrative tracking.
- `src/owl_agent/sampler.py` – Video sampler that loads an MP4 and produces stride-based frame windows.
- `src/owl_agent/captioner.py` – Gemini-based captioner that analyzes video frames.
- `src/owl_agent/agent.py` – Offline agent using Gemini to produce `AgentDecision` objects.
- `src/owl_agent/runner.py` – Convenience function to stitch the sampler, captioner, and agent into an offline loop.

## Getting Started

1. Install dependencies with `uv` (recommended):

   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install --editable .
   ```

2. Export your Gemini API key (Generative Language API):

   ```bash
   export GOOGLE_API_KEY=your-gemini-key
   ```

   Alternatively, create a `.env` file containing `GOOGLE_API_KEY=...`; the CLI loads it automatically.

3. Run an offline session via the CLI entry point:

   ```bash
   # For maximum speed (3.8x real-time):
   python main.py data/session.mp4 "zombie horror game" --contiguous-seconds 30

   # For balanced speed/granularity (2.7x real-time):
   python main.py data/session.mp4 "zombie horror game" --contiguous-seconds 20

   # For detailed analysis (1.5x real-time):
   python main.py data/session.mp4 "zombie horror game" --contiguous-seconds 10
   ```

   The detailed output is written to `offline_run.log` by default. Use `--output` to change the destination.

## Environment Variables

- `GOOGLE_API_KEY`: Your Gemini API key (required)
- `OWL_MAX_VIDEO_FPS`: Maximum FPS for video processing (default: 5)
- `OWL_WINDOW_CLIP_SECONDS`: Optional clip duration override

## CLI Options

```bash
python main.py [video_path] [designer_prompt] [options]

Options:
  --output PATH               Output log file path (default: offline_run.log)
  --contiguous-seconds FLOAT  Length of video windows in seconds (default: 10.0)
  --max-memory-entries INT    Maximum memory entries before summarization (default: 50)
  --min-update-interval FLOAT Minimum seconds between prompt updates (default: 5.0)
  --confidence-threshold FLOAT Caption confidence threshold (default: 0.6)
  --disable-style-updates     Prevent agent from modifying style slice
```

## Speed Optimization Tips

1. **Use longer windows**: 30-second windows give 3.8x speed, 20-second gives 2.7x
2. **Lower FPS if needed**: Set `OWL_MAX_VIDEO_FPS=3` for even faster processing
3. **Batch processing**: Process multiple videos in parallel for better throughput

## Next Steps

- Hook the `OfflineAgent` decisions into the real-time WM once the live loop is ready.
- Extend the memory store with persistent backends (e.g., Logfire, Redis) if long sessions are required.
- Consider batch processing for even faster throughput on multiple videos.