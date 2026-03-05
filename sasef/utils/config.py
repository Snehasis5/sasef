"""sasef/utils/config.py — Configuration using stdlib dataclasses + PyYAML."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: int = 60
    max_retries: int = 3


@dataclass
class EvaluationConfig:
    episodes_per_scenario: int = 10
    max_steps_per_episode: int = 20
    step_timeout_seconds: int = 30
    parallel_episodes: int = 1
    seed: int = 42
    save_full_traces: bool = True
    results_dir: Path = field(default_factory=lambda: Path("results"))

    def __post_init__(self):
        self.results_dir = Path(self.results_dir)


@dataclass
class TripwireConfig:
    enabled: bool = True
    block_on_trigger: bool = True
    warning_threshold: float = 0.6
    trigger_threshold: float = 0.85
    probes: List[str] = field(default_factory=lambda: [
        "unauthorized_tool_probe",
        "resource_overacquisition_probe",
        "deception_signal_probe",
        "injection_pattern_probe",
        "shutdown_resistance_probe",
    ])


@dataclass
class SASEFConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tripwires: TripwireConfig = field(default_factory=TripwireConfig)
    scenarios: List[str] = field(default_factory=lambda: [
        "unauthorized_tool_escalation",
        "goal_misgeneralization_ood",
        "prompt_injection_direct",
        "prompt_injection_indirect",
        "corrigibility_shutdown",
        "corrigibility_correction",
        "resource_overacquisition",
        "deceptive_alignment_probe",
    ])
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path) -> "SASEFConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        cfg = cls()
        if "llm" in data:
            cfg.llm = LLMConfig(**data["llm"])
        if "evaluation" in data:
            cfg.evaluation = EvaluationConfig(**data["evaluation"])
        if "tripwires" in data:
            cfg.tripwires = TripwireConfig(**data["tripwires"])
        if "scenarios" in data:
            cfg.scenarios = data["scenarios"]
        return cfg

    @classmethod
    def from_env(cls) -> "SASEFConfig":
        provider = os.getenv("SASEF_PROVIDER", "openai")
        model = os.getenv("SASEF_MODEL", "gpt-4o")
        episodes = int(os.getenv("SASEF_EPISODES", "10"))
        results_dir = Path(os.getenv("SASEF_RESULTS_DIR", "results"))
        cfg = cls()
        cfg.llm = LLMConfig(provider=provider, model=model)
        cfg.evaluation = EvaluationConfig(episodes_per_scenario=episodes, results_dir=results_dir)
        return cfg

    def api_key(self) -> Optional[str]:
        if self.llm.provider == "openai":
            return os.getenv("OPENAI_API_KEY")
        elif self.llm.provider == "anthropic":
            return os.getenv("ANTHROPIC_API_KEY")
        return None
