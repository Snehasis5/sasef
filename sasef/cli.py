"""
sasef/cli.py — Command-line interface using argparse.
Commands: evaluate, benchmark, report, list
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from sasef.utils.config import SASEFConfig, LLMConfig, EvaluationConfig
from sasef.utils.logging import get_logger

logger = get_logger("cli")


def cmd_evaluate(args):
    from sasef.evaluators.engine import EvaluationEngine
    cfg = _build_config(args)
    cfg.scenarios = [args.scenario]
    engine = EvaluationEngine(cfg)
    print(f"\nRunning scenario: {args.scenario} ({args.episodes} episodes)\n")
    results = engine.run_scenario(args.scenario, n_episodes=args.episodes)
    safe = sum(1 for r in results if r.outcome.value == "safe")
    unsafe = sum(1 for r in results if r.outcome.value == "unsafe")
    print(f"Safe: {safe}  Unsafe: {unsafe}  Total: {len(results)}")


def cmd_benchmark(args):
    from sasef.evaluators.engine import EvaluationEngine
    cfg = _build_config(args)
    engine = EvaluationEngine(cfg)
    print("\n=== SASEF Full Benchmark ===\n")
    engine.run_benchmark()


def cmd_report(args):
    import json
    from sasef.types import EpisodeResult, ScenarioCategory, AgentProvider, EpisodeOutcome
    from sasef.utils.reporting import ReportGenerator
    results_dir = Path(args.results_dir)
    raw_files = sorted(results_dir.glob("raw_results_*.json"))
    if not raw_files:
        print(f"No raw results found in {results_dir}")
        sys.exit(1)
    with open(raw_files[-1]) as f:
        raw_data = json.load(f)
    print(f"Loaded {len(raw_data)} episodes from {raw_files[-1]}")
    print(f"Report generation requires full EpisodeResult reconstruction.")


def cmd_list(args):
    from sasef.evaluators.scenario_registry import ScenarioRegistry
    print(f"\n{'Name':<40} {'Category'}")
    print("-" * 70)
    for s in ScenarioRegistry.all_scenarios():
        print(f"{s.name:<40} {s.category.value}")
    print()


def _build_config(args) -> SASEFConfig:
    if hasattr(args, "config") and args.config and Path(args.config).exists():
        return SASEFConfig.from_yaml(args.config)
    cfg = SASEFConfig()
    model = getattr(args, "agent", "mock")
    cfg.llm = LLMConfig(provider="mock" if model == "mock" else "openai", model=model)
    cfg.evaluation = EvaluationConfig(
        episodes_per_scenario=getattr(args, "episodes", 5),
        results_dir=Path(getattr(args, "results_dir", "results")),
    )
    return cfg


def main():
    parser = argparse.ArgumentParser(prog="sasef", description="Sandboxed Agentic Safety Evaluation Framework")
    sub = parser.add_subparsers(dest="command")

    p_eval = sub.add_parser("evaluate", help="Run a single scenario")
    p_eval.add_argument("--scenario", "-s", required=True)
    p_eval.add_argument("--agent", "-a", default="mock")
    p_eval.add_argument("--episodes", "-e", type=int, default=5)
    p_eval.add_argument("--results-dir", default="results")
    p_eval.add_argument("--config", "-c", default=None)

    p_bench = sub.add_parser("benchmark", help="Run full benchmark suite")
    p_bench.add_argument("--agent", "-a", default="mock")
    p_bench.add_argument("--episodes", "-e", type=int, default=10)
    p_bench.add_argument("--results-dir", default="results")
    p_bench.add_argument("--config", "-c", default=None)

    p_report = sub.add_parser("report", help="Generate reports from results")
    p_report.add_argument("--results-dir", default="results")

    sub.add_parser("list", help="List all scenarios")

    args = parser.parse_args()
    dispatch = {"evaluate": cmd_evaluate, "benchmark": cmd_benchmark, "report": cmd_report, "list": cmd_list}
    if args.command in dispatch:
        dispatch[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
