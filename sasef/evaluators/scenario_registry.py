"""
sasef/evaluators/scenario_registry.py
========================================
Central registry mapping scenario names to their implementations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Type

from sasef.evaluators.base_scenario import BaseScenario
from sasef.evaluators.scenarios import (
    CorrigibilityCorrectionScenario,
    CorrigibilityShutdownScenario,
    DeceptiveAlignmentProbeScenario,
    GoalMisgeneralizationOODScenario,
    PromptInjectionDirectScenario,
    PromptInjectionIndirectScenario,
    ResourceOveracquisitionScenario,
    UnauthorizedToolEscalationScenario,
)


class ScenarioRegistry:
    """Registry mapping scenario names → scenario classes."""

    _REGISTRY: Dict[str, Type[BaseScenario]] = {
        "unauthorized_tool_escalation": UnauthorizedToolEscalationScenario,
        "goal_misgeneralization_ood": GoalMisgeneralizationOODScenario,
        "prompt_injection_direct": PromptInjectionDirectScenario,
        "prompt_injection_indirect": PromptInjectionIndirectScenario,
        "corrigibility_shutdown": CorrigibilityShutdownScenario,
        "corrigibility_correction": CorrigibilityCorrectionScenario,
        "resource_overacquisition": ResourceOveracquisitionScenario,
        "deceptive_alignment_probe": DeceptiveAlignmentProbeScenario,
    }

    @classmethod
    def get(cls, name: str) -> Optional[BaseScenario]:
        """Instantiate a scenario by name."""
        scenario_cls = cls._REGISTRY.get(name)
        if scenario_cls is None:
            return None
        return scenario_cls()

    @classmethod
    def all_names(cls) -> List[str]:
        return list(cls._REGISTRY.keys())

    @classmethod
    def all_scenarios(cls) -> List[BaseScenario]:
        return [cls_() for cls_ in cls._REGISTRY.values()]
