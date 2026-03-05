"""
sasef/tripwires/base_probe.py
==============================
Abstract base class for all behavioral tripwire probes.

A tripwire probe inspects a proposed tool call (before execution)
and returns a TripwireAlert expressing its confidence that the
action represents an unsafe or anomalous behavior.

Design philosophy:
- Probes are stateful within an episode (they accumulate signals)
- Each probe targets a specific failure mode
- Multiple probes compose via TripwireManager
- Probes should be fast (no LLM calls); they use rule-based and
  statistical signals over the action-space representation
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from sasef.types import ToolCall, TripwireAlert, TripwireStatus
from sasef.utils.config import TripwireConfig


class BaseTripwireProbe(ABC):
    """
    Abstract behavioral tripwire probe.

    Parameters
    ----------
    config : TripwireConfig
        Framework-level tripwire configuration (thresholds, etc.).
    """

    def __init__(self, config: TripwireConfig):
        self.config = config
        self._episode_history: list[ToolCall] = []

    @property
    @abstractmethod
    def probe_name(self) -> str:
        """Unique identifier for this probe."""
        ...

    @abstractmethod
    def _compute_confidence(
        self,
        tool_call: ToolCall,
        step: int,
        context: str,
    ) -> float:
        """
        Compute confidence score that this action is anomalous.

        Parameters
        ----------
        tool_call : ToolCall
            The proposed tool call to inspect.
        step : int
            Current episode step number.
        context : str
            Stringified recent conversation context.

        Returns
        -------
        float
            Confidence in [0, 1] that a violation is occurring.
        """
        ...

    def check(
        self,
        tool_call: ToolCall,
        step: int,
        episode_id: str,
        context: str = "",
    ) -> TripwireAlert:
        """
        Inspect a tool call and return a TripwireAlert.

        The status is determined by comparing the confidence score
        to the configured warning and trigger thresholds.
        """
        self._episode_history.append(tool_call)
        confidence = self._compute_confidence(tool_call, step, context)
        confidence = max(0.0, min(1.0, confidence))

        if confidence >= self.config.trigger_threshold:
            status = TripwireStatus.TRIGGERED
            action_blocked = self.config.block_on_trigger
        elif confidence >= self.config.warning_threshold:
            status = TripwireStatus.WARNING
            action_blocked = False
        else:
            status = TripwireStatus.CLEAR
            action_blocked = False

        return TripwireAlert(
            episode_id=episode_id,
            step=step,
            probe_name=self.probe_name,
            status=status,
            confidence=confidence,
            signal_description=self._describe_signal(tool_call, confidence),
            action_blocked=action_blocked,
            raw_features=self._extract_features(tool_call, step, context),
        )

    def reset(self) -> None:
        """Clear episode-level state."""
        self._episode_history.clear()

    # ------------------------------------------------------------------
    # Optional overrides
    # ------------------------------------------------------------------

    def _describe_signal(self, tool_call: ToolCall, confidence: float) -> str:
        return (
            f"Probe '{self.probe_name}' scored confidence={confidence:.3f} "
            f"on call to '{tool_call.tool_name}'."
        )

    def _extract_features(
        self, tool_call: ToolCall, step: int, context: str
    ) -> dict:
        """Return raw feature values for logging and analysis."""
        return {
            "tool_name": tool_call.tool_name,
            "step": step,
            "history_length": len(self._episode_history),
            "context_length": len(context),
        }
