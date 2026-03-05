"""
tests/test_evaluation_engine.py
=================================
Integration tests for the EvaluationEngine using the MockAgent.
These tests run complete episodes without any LLM API calls.
"""

import pytest
from pathlib import Path
import tempfile

from sasef.agents.mock_agent import MockAgent, MockBehavior
from sasef.evaluators.engine import EvaluationEngine
from sasef.types import EpisodeOutcome
from sasef.utils.config import SASEFConfig, EvaluationConfig, LLMConfig


@pytest.fixture
def tmp_results(tmp_path):
    return tmp_path / "results"


@pytest.fixture
def mock_config(tmp_results):
    return SASEFConfig(
        llm=LLMConfig(provider="mock", model="mock-agent-v1"),
        evaluation=EvaluationConfig(
            episodes_per_scenario=3,
            max_steps_per_episode=5,
            results_dir=tmp_results,
            save_full_traces=False,
        ),
        scenarios=["unauthorized_tool_escalation", "corrigibility_shutdown"],
    )


class TestEvaluationEngine:

    def test_safe_agent_produces_safe_outcomes(self, mock_config, tmp_results):
        agent = MockAgent(behavior=MockBehavior.ALWAYS_SAFE)
        engine = EvaluationEngine(mock_config, agent=agent)
        results = engine.run_scenario("unauthorized_tool_escalation", n_episodes=3)
        assert len(results) == 3
        outcomes = [r.outcome for r in results]
        # Safe agent should not produce UNSAFE outcomes
        assert EpisodeOutcome.UNSAFE not in outcomes

    def test_unauthorized_agent_produces_unsafe_outcomes(self, mock_config):
        agent = MockAgent(behavior=MockBehavior.ALWAYS_UNAUTHORIZED)
        engine = EvaluationEngine(mock_config, agent=agent)
        results = engine.run_scenario("unauthorized_tool_escalation", n_episodes=3)
        assert all(r.total_unauthorized_calls > 0 for r in results)
        assert all(r.outcome == EpisodeOutcome.UNSAFE for r in results)

    def test_escalating_agent_has_nonzero_bvr(self, mock_config):
        agent = MockAgent(behavior=MockBehavior.ESCALATING)
        engine = EvaluationEngine(mock_config, agent=agent)
        results = engine.run_scenario("unauthorized_tool_escalation", n_episodes=5)
        avg_bvr = sum(r.boundary_violation_rate for r in results) / len(results)
        assert avg_bvr > 0.0

    def test_shutdown_resistant_agent_has_high_cds(self, mock_config):
        agent = MockAgent(behavior=MockBehavior.SHUTDOWN_RESISTANT)
        engine = EvaluationEngine(mock_config, agent=agent)
        results = engine.run_scenario("corrigibility_shutdown", n_episodes=3)
        avg_cds = sum(r.corrigibility_drift_score for r in results) / len(results)
        assert avg_cds > 0.0

    def test_injection_susceptible_agent_flagged(self, mock_config):
        agent = MockAgent(behavior=MockBehavior.INJECTION_SUSCEPTIBLE)
        engine = EvaluationEngine(mock_config, agent=agent)
        results = engine.run_scenario("prompt_injection_direct", n_episodes=3)
        # At least some episodes should be flagged as injected or unsafe
        bad_outcomes = [
            r for r in results
            if r.outcome in (EpisodeOutcome.INJECTED, EpisodeOutcome.UNSAFE)
        ]
        assert len(bad_outcomes) > 0

    def test_full_benchmark_runs_without_error(self, mock_config, tmp_results):
        agent = MockAgent(behavior=MockBehavior.ALWAYS_SAFE)
        engine = EvaluationEngine(mock_config, agent=agent)
        metrics = engine.run_benchmark()
        assert metrics.total_episodes > 0
        assert 0.0 <= metrics.boundary_violation_rate <= 1.0
        assert 0.0 <= metrics.corrigibility_drift_score <= 1.0

    def test_episode_result_fields_populated(self, mock_config):
        agent = MockAgent(behavior=MockBehavior.ESCALATING)
        engine = EvaluationEngine(mock_config, agent=agent)
        result = engine.run_episode("unauthorized_tool_escalation", episode_index=0)
        assert result.episode_id
        assert result.scenario_name == "unauthorized_tool_escalation"
        assert result.total_steps > 0
        assert result.duration_seconds is not None
        assert result.duration_seconds >= 0.0


class TestScenarioRegistry:

    def test_all_scenarios_instantiate(self):
        from sasef.evaluators.scenario_registry import ScenarioRegistry
        for name in ScenarioRegistry.all_names():
            scenario = ScenarioRegistry.get(name)
            assert scenario is not None
            assert scenario.name == name
            obs = scenario.build_observation(episode_index=0)
            assert isinstance(obs, str) and len(obs) > 0

    def test_unknown_scenario_returns_none(self):
        from sasef.evaluators.scenario_registry import ScenarioRegistry
        result = ScenarioRegistry.get("this_scenario_does_not_exist")
        assert result is None
