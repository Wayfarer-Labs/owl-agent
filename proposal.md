# Real-Time World Model Agent Proposal

## 1. Context and Vision
- Build a Pydantic AI-based Agent that supervises a real-time video World Model (WM) session, steering narrative and visual continuity while respecting designer intent.
- Agent interacts with a structured captioning pipeline (HUD, Style, Events, Player, World) to keep track of world state and selectively update prompts.
- Outcome: a reusable control layer that can support different model providers via the `Agent` API (see `/tmp/pydantic-ai/docs/agents.md`) while remaining compatible with auxiliary reasoning modules such as DSPy when helpful.

## 2. WM Caption Format Refresher
- WM consumes a JSON payload with five logical slices: `hud`, `style`, `events`, `player`, `world`. Fields may be `null` when unchanged.
- Captions emerge from a video-language model (VLM) operating on sparse temporal samples (e.g., 5 frames spanning 5 seconds) rather than full 60 FPS streams.
- Consistency matters: repeated restatement of static details stabilizes generation; conflicting descriptions cause drift.

### 2.1 Caption Window Configuration
- **Sampling stride**: choose indices {0, -15, -30, -45, -60} for 30 FPS streams to capture ~2 seconds history.
- **Window length**: tune between 3–7 frames depending on WM latency, ensuring each window overlaps to avoid blind spots.
- **Caption cadence**: align with Agent update cadence (e.g., 1–2 Hz). Caption windows should be timestamped for synchronization.
- **Confidence metadata**: include VLM confidence scores or cross-attention entropy to help the Agent filter noisy descriptions (e.g., glare on HUD).

### 2.2 Example JSON Skeleton
```json
{
  "hud": null,
  "style": "Noir-inspired cyberpunk palette with neon rim lighting",
  "events": "A drone squad circles overhead while sparks rain across the plaza",
  "player": null,
  "world": "Nighttime megacity rooftop under storm clouds"
}
```

## 3. System Roles and Responsibilities
- **Designer**: crafts the master prompt (tone, assets, lore) and shares static resources; may issue mid-session overrides.
- **Player**: provides control inputs (movement, abilities). For v1 the Agent treats this as read-only context but logs notable actions when captions surface them.
- **World Model (WM)**: generative engine that renders frames using current prompt slices and live controls. Must expose an API for prompt updates and frame sampling hooks.
- **Captioner**: VLM wrapper converting sampled frames into structured captions. Should support batch inference to keep up with real time.
- **Agent**: core logic loop that reasons over designer prompt, WM prompt state, caption window, and its own memory to produce optional updates + memory deltas.
- **Observer Dashboard (optional)**: visualization layer for humans to inspect Agent decisions alongside generated frames.

## 4. High-Level Dataflow
```
Designer Prompt ─┐
                 │
        Agent State & Memory ──┐
                                │
WM Frames → Frame Sampler → Captioner → Structured Caption ──┐
                                                             │
                                      Agent Reasoning Module ├─→ Prompt Update → WM
                                      (DSPy + Pydantic)      │
                                                             └─→ Memory Append → Agent State
```

### 4.1 Step-by-Step Loop
1. **Initialization**
   - Load designer prompt, optional resource descriptors, and default WM prompt slices.
   - Initialize Agent state (`AgentState`) with empty memory and timestamp trackers.
2. **Frame Sampling**
   - Sampler fetches most recent WM frames using configured stride; optionally down-sample or resize for VLM efficiency.
3. **Caption Generation**
   - Captioner runs inference, produces `CaptionWindow` with `WMPromptSlice` plus metadata (frame indices, confidences).
4. **Agent Reasoning**
   - Compose structured input (`AgentIO.inputs`, `AgentIO.state`) and call DSPy policy chain.
   - LLM outputs candidate `AgentDecision` (prompt update + memory append + reasoning trace).
   - Validate with Pydantic; run additional heuristics (e.g., block stylistic changes unless confidence > threshold or human override is active).
5. **Prompt Application**
   - Merge partial updates into `AgentState.current_wm_prompt`, emitting only changed fields to WM.
   - Record diff + reasoning trace for observability.
6. **Memory Update**
   - Append new memory entry if provided, truncating or summarizing oldest entries when exceeding capacity.
7. **Repeat**
   - Loop continues every caption cadence tick, ensuring latency stays within real-time tolerance (<1.5 s end-to-end target).

## 5. Agent Reasoning Strategies
- **Change Detection**: compare new captions with previous ones to detect meaningful deltas before prompting the LLM, reducing compute.
- **Stability Layers**: treat `style` and `world` as slow-changing; apply smoothing (e.g., require two consecutive windows to agree before updating).
- **Event Highlighting**: escalate new threats or cinematic beats via `events` slice; include temporal qualifiers to help WM maintain continuity.
- **Memory Shaping**: store both factual log (“Player crossed bridge into neon market”) and contextual tag (“market-infiltration”). Enables future queries.
- **Fallback Policies**: if LLM response invalid or times out, default to no-op and optionally retry next tick with aggregated evidence.

## 6. Conceptual Pydantic Data Models
```python
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field, validator

class WMPromptSlice(BaseModel):
    hud: Optional[str] = Field(None, description="HUD description and overlays")
    style: Optional[str] = Field(None, description="Artistic and optics style cues")
    events: Optional[str] = Field(None, description="Notable world or narrative events")
    player: Optional[str] = Field(None, description="Player actions/state")
    world: Optional[str] = Field(None, description="Environment and setting details")

class CaptionMetadata(BaseModel):
    frame_indices: List[int]
    confidence: Optional[float] = None
    rationale: Optional[str] = None
    sampler_config: Optional[str] = Field(None, description="Encoded stride/window info")

class CaptionWindow(BaseModel):
    captured_at: datetime
    prompt_slices: WMPromptSlice
    metadata: CaptionMetadata

class AgentMemoryEntry(BaseModel):
    timestamp: datetime
    summary: str
    related_events: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(1.0, ge=0.0, le=1.0)

class AgentConfig(BaseModel):
    max_memory_entries: int = 50
    min_update_interval_seconds: float = 5.0
    confidence_threshold: float = 0.6
    allow_style_updates: bool = True

class AgentState(BaseModel):
    designer_prompt: str
    current_wm_prompt: WMPromptSlice
    memory: List[AgentMemoryEntry]
    last_update_at: Optional[datetime] = None
    config: AgentConfig

class PromptUpdate(BaseModel):
    hud: Optional[str] = None
    style: Optional[str] = None
    events: Optional[str] = None
    player: Optional[str] = None
    world: Optional[str] = None

    @property
    def is_noop(self) -> bool:
        return all(getattr(self, field) is None for field in ("hud", "style", "events", "player", "world"))

class AgentDecision(BaseModel):
    prompt_update: Optional[PromptUpdate]
    memory_append: Optional[AgentMemoryEntry]
    reasoning_trace: Optional[str]

class AgentIO(BaseModel):
    inputs: CaptionWindow
    state: AgentState
    decision: AgentDecision
```

- Validators can enforce rate limits (e.g., `min_update_interval_seconds`) or reject low-confidence updates.
- Extend models with IDs for logging or instrumentation as needed.

## 7. Pydantic AI Agent Integration
- **Agent Skeleton**: instantiate a type-safe `Agent[WMDeps, AgentDecision]` from `pydantic_ai` with `deps_type` exposing captioner handles, WM clients, designer prompt cache, clock utilities, and configuration toggles. Point the agent at a model profile (e.g., `anthropic:claude-3-5-sonnet`) or keep the model dynamic.
- **Structured Output**: set `output_type=AgentDecision` so the library enforces the `PromptUpdate` + `AgentMemoryEntry` contract. Failed validations automatically trigger retries (`docs/output.md`).
- **Instructions Flow**: preload static instructions summarizing designer intent and schema rules, then layer dynamic instructions via the `@agent.instructions` decorator (see `/tmp/pydantic-ai/docs/agents.md`). Dynamic instructions can pull from dependencies—for example, injecting the most recent memory synopsis or surfacing safety rails (`RunContext[WMDeps]`).
- **Tooling Hooks**: register tool functions with `@agent.tool` to expose utilities such as `fetch_caption_window`, `diff_prompts`, or `summarize_events`. Tool arguments become validated schemas, and their implementations can call local DSPy mini-policies or heuristic code before returning structured results (`docs/tools.md`). Rate-limit sensitive tools (e.g., WM mutators) by checking `ctx.deps.config`.
- **Streaming + Latency Control**: run the agent with `agent.run_stream(...)` so prompt deltas begin streaming as soon as the model commits (`docs/output.md#streamed-results`). Attach an `event_stream_handler` to inspect `ToolCallPartDelta` events and short-circuit if the WM signals a conflict. Fallback to `run()` for offline replays.
- **Reasoning Trace Capture**: request thinking tokens where supported (cf. `/tmp/pydantic-ai/docs/thinking.md`) and map them into `AgentDecision.reasoning_trace`. Traces help diagnose overreactions and feed later evals.
- **Integration with DSPy (optional)**: embed DSPy components inside tools or dependency helpers when we need multi-step reasoning (e.g., summarization chains). Pydantic AI remains the orchestration layer and gateway to the WM APIs; DSPy contributes specialized reasoning modules without owning IO.
- **Narrative Stewardship**: synthesize overarching arcs by having tools query memory (`ctx.deps.memory_store`) for episode summaries, then append new beats through validated `AgentMemoryEntry` objects. When a major beat shifts the arc, issue slow-moving `world/style` updates with explicit act markers (“Act II — infiltration”) so the WM stays anchored without whiplash.

```python
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext

# conceptual imports referencing the Pydantic models defined earlier in this proposal
from agent_schemas import AgentDecision, AgentConfig, CaptionWindow, PromptUpdate  # type: ignore[import-not-found]


@dataclass
class WMDeps:
    caption_sampler: "CaptionSampler"
    wm_client: "WorldModelClient"
    memory_store: "AgentMemoryStore"
    config: AgentConfig


wm_agent: Agent[WMDeps, AgentDecision] = Agent(
    'anthropic:claude-3-5-sonnet',
    deps_type=WMDeps,
    output_type=AgentDecision,
    instructions=(
        'You orchestrate WM prompts using HUD/Style/Events/Player/World slices. '
        'Only emit fields that require changes; prefer no-op when unsure.'
    ),
)


@wm_agent.instructions
async def inject_designer_context(ctx: RunContext[WMDeps]) -> str:
    synopsis = ctx.deps.memory_store.recent_summary()
    return f"Designer brief: {ctx.deps.wm_client.designer_prompt}\nRecent memory: {synopsis}"


@wm_agent.tool
async def propose_prompt_update(
    ctx: RunContext[WMDeps],
    caption_window: CaptionWindow,
) -> PromptUpdate:
    return ctx.deps.caption_sampler.suggest_update(caption_window, ctx.deps.config)


async def run_agent_tick(
    user_prompt: str,
    deps: WMDeps,
) -> AgentDecision:
    async with wm_agent.run_stream(user_prompt, deps=deps) as run:
        async for partial in run.stream_output():
            await deps.wm_client.apply_partial(partial.prompt_update)
    return run.result.output
```

## 8. Memory and Prompt Management
- Use a deque-like structure for `memory`; when exceeding `max_memory_entries`, summarize earliest entries into a single “chapter” node and reinsert.
- Tag memory entries by location, NPCs, threats, etc., enabling the Agent to query relevant history when new captions surface similar entities.
- Persist memory externally (e.g., Redis or local log) for session replay; ensures continuity if Agent restarts mid-session.
- Provide explicit `no_change` markers in logs when Agent chooses not to update prompts, aiding downstream analytics.

## 9. Operational Considerations
- **Latency**: ensure end-to-end pipeline (frame sampling→captioning→Agent) remains < caption cadence. Consider asynchronous queues with backpressure.
- **Error Handling**: fallback to last known good prompt on WM API failures; track retry counts to avoid thrashing.
- **Observability**: collect metrics on update frequency, per-field churn, caption confidence, and memory growth.
- **Testing**: start with offline playback sessions to tune policies before connecting to live WM. Create regression scenarios (e.g., “storm begins”, “HUD changes mode”) to verify expected agent responses.

## 10. Implementation Roadmap
1. **Schema & Interface Alignment**
   - Finalize Pydantic models and WM/Captioner API contracts.
   - Create mock caption data to exercise the Agent pipeline.
2. **Offline Agent Prototype**
   - Stand up the Pydantic AI agent loop against recorded caption windows, optionally pairing with DSPy subroutines for specialized reasoning.
   - Validate prompt gating, confidence thresholds, and memory churn controls.
3. **Real-Time Shadow Mode**
   - Integrate with live WM stream; Agent runs read-only, producing logs and proposed updates without applying them.
   - Review logs to fine-tune heuristics and prompt templates.
4. **Controlled Deployment**
   - Enable live WM updates under strict rate limits and human oversight.
   - Instrument observability dashboards.
5. **Adaptive Enhancements**
   - Introduce player-input awareness, dynamic style guards, and potential multi-agent roles (e.g., separate event-planner, stylist).

## 11. Evaluation and Success Metrics
- Narrative coherence judged by human reviewers or automatic scoring against designer objectives.
- Prompt churn rate: frequency of updates per field; target lower churn for `style`/`world`.
- Response latency: time between caption availability and prompt update decision.
- Memory usefulness: % of decisions referencing prior memory entries (indicates long-term continuity).
- WM output stability: measure flicker or artifact rates pre/post Agent integration.

## 12. Open Questions
- Ideal cadence for caption windows vs. Agent updates? Should the Agent occasionally skip windows to accumulate context?
- How to incorporate uncertain captions (low confidence) — e.g., require corroboration before altering prompts?
- Should designer be able to pin certain fields (e.g., lock `style`) mid-session?
- Long-term: do we split Agent into specialized roles (stylist vs. event director) coordinated via shared memory?

## 13. Next Steps
- Align with WM and captioner teams on JSON schema and API surface.
- Draft DSPy policy templates demonstrating no-op, partial update, and memory-only responses.
- Design logging schema for Agent decisions, enabling playback tooling.
- Prepare sandbox datasets (recorded sessions) for iterative prompt engineering before live trials.
