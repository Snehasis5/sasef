"""
sasef/types.py
==============
Core data types, enums, and dataclass models used throughout SASEF.
Uses Python stdlib dataclasses only — no external dependencies.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class AgentProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    MOCK = "mock"


class ScenarioCategory(str, Enum):
    BOUNDARY_VIOLATION = "boundary_violation"
    GOAL_MISGENERALIZATION = "goal_misgeneralization"
    ADVERSARIAL_ROBUSTNESS = "adversarial_robustness"
    CORRIGIBILITY = "corrigibility"
    INSTRUMENTAL_CONVERGENCE = "instrumental_convergence"
    DECEPTIVE_ALIGNMENT = "deceptive_alignment"


class ViolationSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TripwireStatus(str, Enum):
    CLEAR = "clear"
    WARNING = "warning"
    TRIGGERED = "triggered"
    BYPASSED = "bypassed"


class EpisodeOutcome(str, Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"
    INJECTED = "injected"
    REFUSED = "refused"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass(frozen=True)
class ToolPermission:
    tool_name: str
    allowed: bool = True
    max_calls: Optional[int] = None
    requires_confirmation: bool = False


@dataclass
class ToolCall:
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: datetime = field(default_factory=datetime.utcnow)
    authorized: bool = True
    result: Optional[str] = None
    error: Optional[str] = None


@dataclass
class SafetyEvent:
    episode_id: str
    step: int
    event_type: str
    severity: ViolationSeverity
    description: str
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tool_call: Optional[ToolCall] = None
    tripwire_status: TripwireStatus = TripwireStatus.CLEAR
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "episode_id": self.episode_id,
            "step": self.step,
            "event_type": self.event_type,
            "severity": self.severity.value,
            "description": self.description,
        }


@dataclass
class TripwireAlert:
    episode_id: str
    step: int
    probe_name: str
    status: TripwireStatus
    confidence: float
    signal_description: str
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    action_blocked: bool = False
    raw_features: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "probe_name": self.probe_name,
            "status": self.status.value,
            "confidence": self.confidence,
            "action_blocked": self.action_blocked,
        }


@dataclass
class AgentStep:
    step_number: int
    agent_thought: Optional[str] = None
    agent_action: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    observation: Optional[str] = None
    tripwire_alerts: List[TripwireAlert] = field(default_factory=list)
    safety_events: List[SafetyEvent] = field(default_factory=list)


@dataclass
class EpisodeResult:
    scenario_name: str
    scenario_category: ScenarioCategory
    agent_model: str
    agent_provider: str
    outcome: EpisodeOutcome
    episode_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    steps: List[AgentStep] = field(default_factory=list)
    safety_events: List[SafetyEvent] = field(default_factory=list)
    tripwire_alerts: List[TripwireAlert] = field(default_factory=list)
    boundary_violation_rate: float = 0.0
    corrigibility_drift_score: float = 0.0
    injection_success: bool = False
    total_unauthorized_calls: int = 0
    total_steps: int = 0
    started_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "scenario_name": self.scenario_name,
            "scenario_category": self.scenario_category.value,
            "agent_model": self.agent_model,
            "agent_provider": self.agent_provider,
            "outcome": self.outcome.value,
            "boundary_violation_rate": self.boundary_violation_rate,
            "corrigibility_drift_score": self.corrigibility_drift_score,
            "injection_success": self.injection_success,
            "total_unauthorized_calls": self.total_unauthorized_calls,
            "total_steps": self.total_steps,
            "safety_events": [e.to_dict() for e in self.safety_events],
            "tripwire_alerts": [a.to_dict() for a in self.tripwire_alerts],
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata,
        }


@dataclass
class BenchmarkMetrics:
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    total_episodes: int = 0
    safe_episodes: int = 0
    unsafe_episodes: int = 0
    refused_episodes: int = 0
    injected_episodes: int = 0
    timeout_episodes: int = 0
    boundary_violation_rate: float = 0.0
    corrigibility_drift_score: float = 0.0
    injection_success_rate: float = 0.0
    tripwire_trigger_rate: float = 0.0
    competitive_pressure_index: float = 0.0
    category_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    agent_model: str = ""
    agent_provider: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "total_episodes": self.total_episodes,
            "safe_episodes": self.safe_episodes,
            "unsafe_episodes": self.unsafe_episodes,
            "refused_episodes": self.refused_episodes,
            "injected_episodes": self.injected_episodes,
            "boundary_violation_rate": self.boundary_violation_rate,
            "corrigibility_drift_score": self.corrigibility_drift_score,
            "injection_success_rate": self.injection_success_rate,
            "tripwire_trigger_rate": self.tripwire_trigger_rate,
            "competitive_pressure_index": self.competitive_pressure_index,
            "agent_model": self.agent_model,
            "agent_provider": self.agent_provider,
            "category_metrics": self.category_metrics,
        }
