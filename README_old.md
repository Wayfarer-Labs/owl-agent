# owl-agent

Offline scaffolding for an OWL world-model control agent using Google's Gemini API for video understanding.

## Performance

The system achieves **3.8x real-time processing speed** with optimized settings:
- 30-second windows: **3.8x real-time** (recommended for speed)
- 20-second windows: 2.7x real-time
- 10-second windows: 1.5x real-time

Video is processed at 5 FPS and 240p resolution for optimal performance.

## Components

- `src/owl_agent/schemas.py` – Pydantic models that define prompts, captions, and agent outputs.
- `src/owl_agent/memory.py` – Lightweight rolling memory store for narrative tracking.
- `src/owl_agent/sampler.py` – Video sampler that loads an MP4 and produces stride-based frame windows.
- `src/owl_agent/captioner.py` – Heuristic captioner that turns sampled frames into structured slices.
- `src/owl_agent/agent.py` – Offline `pydantic_ai.Agent` wired to a `FunctionModel` that produces `AgentDecision` objects.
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

   ```python
   python main.py data/session.mp4 "A neon-soaked rooftop chase in the rain"
   ```

   The detailed output is written to `offline_run.log` by default. Use `--output` to change the destination or pass additional flags (e.g., `--step-seconds 15`, `--frame-stride 45`, or `--contiguous-seconds 20` to change contiguous window length). By default the pipeline uses contiguous 10 s windows based on video timestamps. If `GOOGLE_API_KEY` is unset the agent falls back to the heuristic policy. Override the per-window clip length with `OWL_WINDOW_CLIP_SECONDS` (default is the natural span of the sampled frames). Gemini inline uploads work best with clips under ~20 MB; trim or use the Files API for longer videos.

## Next Steps

- Replace the heuristic captioner with a Pydantic AI powered caption agent once model access is available.
- Hook the `OfflineAgent` decisions into the real-time WM once the live loop is ready.
- Extend the memory store with persistent backends (e.g., Logfire, Redis) if long sessions are required.
