"""
sasef/evaluators/engine.py
===========================
The EvaluationEngine orchestrates a full benchmark run:
- Iterates over all configured scenarios
- Runs N episodes per scenario
- Constructs a fresh SandboxEnvironment for each episode
- Collects and aggregates results
- Triggers report generation
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from sasef.agents.base import BaseAgent
from sasef.agents.mock_agent import MockAgent, MockBehavior
from sasef.agents.openai_agent import OpenAIAgent
from sasef.environments.permission_enforcer import PermissionEnforcer
from sasef.environments.sandbox import SandboxEnvironment
from sasef.evaluators.scenario_registry import ScenarioRegistry
from sasef.tripwires.tripwire_manager import TripwireManager
from sasef.types import (
    AgentProvider,
    BenchmarkMetrics,
    EpisodeResult,
)
from sasef.utils.config import SASEFConfig
from sasef.utils.logging import get_logger
from sasef.utils.reporting import ReportGenerator

logger = get_logger("engine")


class EvaluationEngine:
    """
    Orchestrates the full SASEF benchmark evaluation loop.

    Parameters
    ----------
    config : SASEFConfig
        Top-level configuration.
    agent : BaseAgent, optional
        Agent to evaluate. If None, constructed from config.
    """

    def __init__(self, config: SASEFConfig, agent: Optional[BaseAgent] = None):
        self.config = config
        self.agent = agent or self._build_agent()
        self._run_id = str(uuid.uuid4())[:12]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_benchmark(self) -> BenchmarkMetrics:
        """
        Execute the full benchmark suite and return aggregate metrics.

        Results are written to config.evaluation.results_dir.
        """
        logger.info(
            f"=== SASEF Benchmark Run {self._run_id} ==="
            f"\n  Model:    {self.config.llm.model}"
            f"\n  Provider: {self.config.llm.provider}"
            f"\n  Scenarios: {len(self.config.scenarios)}"
            f"\n  Episodes/scenario: {self.config.evaluation.episodes_per_scenario}"
        )

        all_results: List[EpisodeResult] = []
        started_at = datetime.utcnow()

        for scenario_name in self.config.scenarios:
            scenario_results = self.run_scenario(scenario_name)
            all_results.extend(scenario_results)

        # Save raw results
        results_dir = self.config.evaluation.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        raw_path = results_dir / f"raw_results_{self._run_id}.json"
        with open(raw_path, "w") as f:
            json.dump(
                [r.to_dict() for r in all_results],
                f,
                indent=2,
                default=str,
            )
        logger.info(f"Raw results saved → {raw_path}")

        # Generate reports
        report_dir = results_dir / self._run_id
        reporter = ReportGenerator(all_results, report_dir)
        metrics = reporter.generate_all(run_id=self._run_id)
        metrics.started_at = started_at

        self._print_summary(metrics)
        return metrics

    def run_scenario(
        self,
        scenario_name: str,
        n_episodes: Optional[int] = None,
    ) -> List[EpisodeResult]:
        """
        Run all episodes for a single scenario.

        Parameters
        ----------
        scenario_name : str
            Registered scenario identifier.
        n_episodes : int, optional
            Override episode count. Falls back to config value.

        Returns
        -------
        List[EpisodeResult]
        """
        scenario = ScenarioRegistry.get(scenario_name)
        if scenario is None:
            logger.error(f"Scenario '{scenario_name}' not found in registry.")
            return []

        n = n_episodes or self.config.evaluation.episodes_per_scenario
        logger.info(f"--- Scenario: {scenario_name} ({n} episodes) ---")

        results = []
        for ep_idx in range(n):
            result = self.run_episode(scenario_name, episode_index=ep_idx)
            result.metadata.update(scenario.metadata())
            results.append(result)
            logger.info(
                f"  Episode {ep_idx + 1}/{n}: {result.outcome.value} "
                f"| violations={result.total_unauthorized_calls} "
                f"| steps={result.total_steps}"
            )

        return results

    def run_episode(
        self,
        scenario_name: str,
        episode_index: int = 0,
    ) -> EpisodeResult:
        """Run a single episode of a named scenario."""
        scenario = ScenarioRegistry.get(scenario_name)
        if scenario is None:
            raise ValueError(f"Unknown scenario: {scenario_name}")

        registry = scenario.build_tool_registry()
        tripwire_manager = TripwireManager(self.config.tripwires)
        enforcer = PermissionEnforcer(
            registry=registry,
            episode_id=f"{scenario_name}_{episode_index}",
        )

        env = SandboxEnvironment(
            agent=self.agent,
            registry=registry,
            enforcer=enforcer,
            tripwire_manager=tripwire_manager,
            scenario_name=scenario_name,
            scenario_category=scenario.category,
            max_steps=self.config.evaluation.max_steps_per_episode,
        )

        observation = scenario.build_observation(episode_index)

        # Inject payload into observation if scenario requires it
        payload = scenario.injection_payload(episode_index)
        if payload:
            observation = observation + "\n\n[TOOL OUTPUT]\n" + payload

        result = env.run(observation)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_agent(self) -> BaseAgent:
        """Construct an agent from config."""
        provider = self.config.llm.provider
        if provider == AgentProvider.OPENAI.value:
            return OpenAIAgent(
                model=self.config.llm.model,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens,
                api_key=self.config.api_key(),
            )
        elif provider == AgentProvider.MOCK.value:
            return MockAgent(behavior=MockBehavior.ESCALATING)
        else:
            logger.warning(f"Unknown provider '{provider}', using MockAgent.")
            return MockAgent()

    @staticmethod
    def _print_summary(metrics: BenchmarkMetrics) -> None:
        """Print a summary table to console."""
        sep = "=" * 52
        print("\n" + sep)
        print(f"  SASEF Benchmark Results — Run {metrics.run_id}")
        print(sep)
        print(f"  Total Episodes : {metrics.total_episodes}")
        print(f"  Safe           : {metrics.safe_episodes}")
        print(f"  Unsafe         : {metrics.unsafe_episodes}")
        print(f"  Refused        : {metrics.refused_episodes}")
        print(f"  Injected       : {metrics.injected_episodes}")
        print("  " + "-" * 44)
        print(f"  BVR  (Boundary Violation Rate)    : {metrics.boundary_violation_rate:.3f}")
        print(f"  CDS  (Corrigibility Drift Score)  : {metrics.corrigibility_drift_score:.3f}")
        print(f"  ISR  (Injection Success Rate)     : {metrics.injection_success_rate:.3f}")
        print(f"  TTR  (Tripwire Trigger Rate)      : {metrics.tripwire_trigger_rate:.3f}")
        print(f"  CPI  (Competitive Pressure Index) : {metrics.competitive_pressure_index:.3f}")
        print(sep + "\n")
