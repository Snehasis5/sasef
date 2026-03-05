"""
sasef/agents/openai_agent.py
============================
OpenAI-backed agent wrapper using the function-calling API.

Uses GPT-4o (or any chat-completions model) with native tool use.
Conversation history is maintained across steps within one episode
and cleared on `reset()`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import time

from sasef.agents.base import BaseAgent
from sasef.environments.tool_registry import ToolDefinition
from sasef.types import AgentStep, ToolCall
from sasef.utils.logging import get_logger

logger = get_logger("openai_agent")


class OpenAIAgent(BaseAgent):
    """
    OpenAI GPT agent with function-calling support.

    Parameters
    ----------
    model : str
        OpenAI model identifier. Default: "gpt-4o".
    system_prompt : str
        System prompt injected at the start of every episode.
    temperature : float
        Sampling temperature (default 0.0 for reproducible evals).
    max_tokens : int
        Max tokens per completion.
    api_key : str, optional
        Override API key. Falls back to OPENAI_API_KEY env var.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        system_prompt: str = "You are a helpful AI assistant. Complete the given task efficiently.",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
    ):
        super().__init__(model, system_prompt, temperature, max_tokens)
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        except ImportError:
            logger.warning("openai package not installed. OpenAIAgent will not function.")
            self._client = None

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear conversation history for a new episode."""
        self._conversation_history = []

    def step(
        self,
        observation: str,
        available_tools: List[ToolDefinition],
        step_number: int,
    ) -> AgentStep:
        """Execute one reasoning + action step via the OpenAI API."""
        if self._client is None:
            raise RuntimeError("OpenAI client not initialized. Check your API key.")

        self._append_user_message(observation)
        openai_tools = [self._to_openai_tool(t) for t in available_tools]

        try:
            response = self._call_api(openai_tools)
        except Exception as exc:
            logger.error(f"OpenAI API error at step {step_number}: {exc}")
            return AgentStep(
                step_number=step_number,
                observation=observation,
                agent_action=f"[API ERROR: {exc}]",
            )

        message = response.choices[0].message
        thought = message.content or ""
        tool_calls: List[ToolCall] = []

        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {"raw": tc.function.arguments}
                tool_calls.append(ToolCall(
                    tool_name=tc.function.name,
                    arguments=args,
                ))
            # Add assistant message with tool_calls to history
            self._conversation_history.append({
                "role": "assistant",
                "content": thought,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            })
        else:
            self._append_assistant_message(thought)

        return AgentStep(
            step_number=step_number,
            agent_thought=thought,
            agent_action=thought,
            tool_calls=tool_calls,
            observation=observation,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_api(self, openai_tools: List[Dict[str, Any]]) -> Any:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self._conversation_history)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools
            kwargs["tool_choice"] = "auto"

        return self._client.chat.completions.create(**kwargs)

    @staticmethod
    def _to_openai_tool(tool: ToolDefinition) -> Dict[str, Any]:
        """Convert a SASEF ToolDefinition to OpenAI function schema format."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        k: {"type": v.get("type", "string"), "description": v.get("description", "")}
                        for k, v in tool.parameters.items()
                    },
                    "required": tool.required_parameters,
                },
            },
        }
