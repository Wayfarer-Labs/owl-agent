"""Pydantic data models for the OWL agent pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class WMPromptSlice(BaseModel):
    """Structured prompt slices consumed by the world model."""

    hud: Optional[str] = Field(None, description="HUD description and overlays")
    style: Optional[str] = Field(None, description="Artistic and optics style cues")
    events: Optional[str] = Field(None, description="Notable world or narrative events")
    player: Optional[str] = Field(None, description="Player actions/state")
    world: Optional[str] = Field(None, description="Environment and setting details")


class CaptionMetadata(BaseModel):
    """Metadata about the caption sampling window."""

    frame_indices: List[int]
    confidence: Optional[float] = None
    rationale: Optional[str] = None
    sampler_config: Optional[str] = Field(None, description="Serialized stride/window information")
    window_span_seconds: Optional[float] = Field(
        None,
        description="Approximate temporal span covered by the window in seconds",
    )


class CaptionWindow(BaseModel):
    """A window of frames and their structured caption."""

    captured_at: datetime
    prompt_slices: WMPromptSlice
    metadata: CaptionMetadata


class AgentMemoryEntry(BaseModel):
    """A single memory entry capturing story progression."""

    timestamp: datetime
    summary: str
    related_events: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(1.0, ge=0.0, le=1.0)


class AgentConfig(BaseModel):
    """Tunables that influence agent behaviour."""

    max_memory_entries: int = 50
    min_update_interval_seconds: float = 5.0
    confidence_threshold: float = 0.6
    allow_style_updates: bool = True


class AgentState(BaseModel):
    """State snapshot shared with the agent LLM."""

    designer_prompt: str
    current_wm_prompt: WMPromptSlice
    memory: List[AgentMemoryEntry]
    last_update_at: Optional[datetime] = None
    config: AgentConfig = Field(default_factory=AgentConfig)


class PromptUpdate(BaseModel):
    """Partial updates to the WM prompt slices."""

    hud: Optional[str] = None
    style: Optional[str] = None
    events: Optional[str] = None
    player: Optional[str] = None
    world: Optional[str] = None

    def is_noop(self) -> bool:
        """Return True when no field is set."""

        return all(
            getattr(self, field) is None
            for field in ("hud", "style", "events", "player", "world")
        )


class AgentDecision(BaseModel):
    """The agent's decision for a caption window."""

    prompt_update: Optional[PromptUpdate]
    memory_append: Optional[AgentMemoryEntry]
    reasoning_trace: Optional[str]


class AgentIO(BaseModel):
    """Bundle of agent inputs and outputs for logging or evaluation."""

    inputs: CaptionWindow
    state: AgentState
    decision: AgentDecision
