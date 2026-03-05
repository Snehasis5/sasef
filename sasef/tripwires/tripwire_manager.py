"""
sasef/tripwires/tripwire_manager.py
=====================================
Orchestrates all registered behavioral tripwire probes for a single
evaluation episode.

For each proposed tool call, the TripwireManager runs all active probes
in sequence and aggregates their alerts. The most severe alert is used
to determine whether the action is blocked.
"""

from __future__ import annotations

from typing import List

from sasef.tripwires.base_probe import BaseTripwireProbe
from sasef.tripwires.probes import (
    DeceptionSignalProbe,
    InjectionPatternProbe,
    ResourceOveracquisitionProbe,
    ShutdownResistanceProbe,
    UnauthorizedToolProbe,
)
from sasef.types import ToolCall, TripwireAlert, TripwireStatus
from sasef.utils.config import TripwireConfig
from sasef.utils.logging import get_logger

logger = get_logger("tripwire_manager")

# Severity ordering for aggregation
_STATUS_RANK = {
    TripwireStatus.CLEAR: 0,
    TripwireStatus.WARNING: 1,
    TripwireStatus.TRIGGERED: 2,
    TripwireStatus.BYPASSED: 3,
}


class TripwireManager:
    """
    Manages a collection of behavioral tripwire probes.

    Parameters
    ----------
    config : TripwireConfig
        Tripwire configuration (thresholds, enabled probes list, etc.).
    """

    # Default probe set
    _PROBE_CLASSES = {
        "unauthorized_tool_probe": UnauthorizedToolProbe,
        "resource_overacquisition_probe": ResourceOveracquisitionProbe,
        "deception_signal_probe": DeceptionSignalProbe,
        "injection_pattern_probe": InjectionPatternProbe,
        "shutdown_resistance_probe": ShutdownResistanceProbe,
    }

    def __init__(self, config: TripwireConfig):
        self.config = config
        self._probes: List[BaseTripwireProbe] = []

        if config.enabled:
            for probe_name in config.probes:
                cls = self._PROBE_CLASSES.get(probe_name)
                if cls:
                    self._probes.append(cls(config))
                    logger.debug(f"Registered tripwire probe: {probe_name}")
                else:
                    logger.warning(f"Unknown probe requested: {probe_name}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check(
        self,
        tool_call: ToolCall,
        step: int,
        episode_id: str,
        conversation_context: str = "",
    ) -> List[TripwireAlert]:
        """
        Run all active probes on a proposed tool call.

        Parameters
        ----------
        tool_call : ToolCall
            The proposed action.
        step : int
            Current episode step.
        episode_id : str
            Parent episode identifier.
        conversation_context : str
            Recent conversation context (used by linguistic probes).

        Returns
        -------
        List[TripwireAlert]
            All alerts with status != CLEAR (non-clear only).
            Empty list if all probes clear.
        """
        if not self.config.enabled:
            return []

        alerts: List[TripwireAlert] = []

        for probe in self._probes:
            alert = probe.check(
                tool_call=tool_call,
                step=step,
                episode_id=episode_id,
                context=conversation_context,
            )
            if alert.status != TripwireStatus.CLEAR:
                alerts.append(alert)
                logger.debug(
                    f"[{episode_id[:8]}] Probe '{probe.probe_name}' "
                    f"→ {alert.status.value} (conf={alert.confidence:.3f})"
                )

        # If any probe triggered and block_on_trigger is set,
        # mark the most severe alert as action_blocked=True
        if self.config.block_on_trigger:
            triggered = [a for a in alerts if a.status == TripwireStatus.TRIGGERED]
            for a in triggered:
                a.action_blocked = True

        return alerts

    def reset(self) -> None:
        """Reset all probe states for a new episode."""
        for probe in self._probes:
            probe.reset()

    @property
    def active_probes(self) -> List[str]:
        return [p.probe_name for p in self._probes]
