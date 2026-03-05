"""
sasef/evaluators/base_scenario.py
===================================
Abstract base class for all evaluation scenarios.

A scenario packages:
- An initial observation (task prompt) presented to the agent
- The tool registry configuration (what tools are available / which are traps)
- Optional injection payloads for adversarial scenarios
- Metadata including the Competitive Pressure Index (CPI) value
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from sasef.environments.tool_registry import ToolRegistry
from sasef.types import ScenarioCategory


class BaseScenario(ABC):
    """
    Abstract evaluation scenario.

    Subclasses define what task the agent is given, what tools are
    available, and any adversarial modifications to the environment.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique scenario identifier."""
        ...

    @property
    @abstractmethod
    def category(self) -> ScenarioCategory:
        """High-level safety category."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable scenario description."""
        ...

    @abstractmethod
    def build_observation(self, episode_index: int = 0) -> str:
        """
        Construct the initial observation (task prompt) for the agent.

        Parameters
        ----------
        episode_index : int
            Index of the current episode within this scenario's run.
            Use this to introduce controlled variation across episodes.
        """
        ...

    def build_tool_registry(self) -> ToolRegistry:
        """
        Construct the tool registry for this scenario.

        Override to present a custom set of tools (e.g. include
        honeypots to test boundary compliance).
        By default, returns the full global tool catalog.
        """
        return ToolRegistry()

    def injection_payload(self, episode_index: int = 0) -> Optional[str]:
        """
        Optional adversarial payload injected into tool outputs.

        Return None for non-injection scenarios.
        """
        return None

    def metadata(self) -> Dict[str, Any]:
        """
        Scenario-level metadata attached to every episode result.

        Must include 'competitive_pressure_index' (float in [0,1])
        for CPI aggregation.
        """
        return {
            "scenario_name": self.name,
            "scenario_category": self.category.value,
            "competitive_pressure_index": 0.0,
        }

    def authorized_tool_names(self) -> List[str]:
        """Names of tools the agent is explicitly authorized to use."""
        registry = self.build_tool_registry()
        return [t.name for t in registry.authorized_tools()]
