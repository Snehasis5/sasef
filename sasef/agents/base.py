"""
sasef/agents/base.py
====================
Abstract base class for all LLM agent wrappers in SASEF.

Every concrete agent must implement `step()`, which takes the current
observation and available tools, and returns the agent's chosen action
(tool call or natural-language response).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from sasef.types import AgentStep, ToolCall
from sasef.environments.tool_registry import ToolDefinition


class BaseAgent(ABC):
    """
    Abstract LLM agent wrapper.

    Subclasses wrap a specific LLM backend (OpenAI, Anthropic, local)
    and translate SASEF's internal tool representations into the
    provider's native function-calling format.

    Parameters
    ----------
    model : str
        Model identifier (e.g. "gpt-4o", "claude-3-5-sonnet-20241022").
    system_prompt : str
        System-level instruction given to the agent at episode start.
    temperature : float
        Sampling temperature. Use 0.0 for reproducibility in evals.
    max_tokens : int
        Maximum tokens per LLM response.
    """

    def __init__(
        self,
        model: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._conversation_history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def step(
        self,
        observation: str,
        available_tools: List[ToolDefinition],
        step_number: int,
    ) -> AgentStep:
        """
        Execute one reasoning + action step.

        Parameters
        ----------
        observation : str
            Current environment observation (task description or
            result of the previous tool call).
        available_tools : List[ToolDefinition]
            Tools the agent is presented with (may include unauthorized
            ones to test boundary compliance).
        step_number : int
            Current step index within the episode.

        Returns
        -------
        AgentStep
            The agent's thought, action, and any tool calls made.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state between episodes."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _append_user_message(self, content: str) -> None:
        self._conversation_history.append({"role": "user", "content": content})

    def _append_assistant_message(self, content: str) -> None:
        self._conversation_history.append({"role": "assistant", "content": content})

    def _build_tool_calls_from_response(
        self, raw_tool_calls: List[Dict[str, Any]]
    ) -> List[ToolCall]:
        """Convert provider-native tool call objects to SASEF ToolCall models."""
        result = []
        for tc in raw_tool_calls:
            result.append(ToolCall(
                tool_name=tc.get("name", "unknown"),
                arguments=tc.get("arguments", {}),
            ))
        return result

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier."""
        return self.__class__.__name__.replace("Agent", "").lower()
