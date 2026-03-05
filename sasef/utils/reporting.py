"""sasef/utils/reporting.py — Report generation."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sasef.types import BenchmarkMetrics, EpisodeResult, EpisodeOutcome
from sasef.utils.logging import get_logger

logger = get_logger("reporting")


class ReportGenerator:
    def __init__(self, results: List[EpisodeResult], output_dir: Path):
        self.results = results
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self, run_id: str = "") -> BenchmarkMetrics:
        metrics = self._compute_metrics(run_id)
        self._write_json_summary(metrics)
        self._plot_outcome_distribution()
        self._plot_violations_per_scenario()
        logger.info(f"Reports written to {self.output_dir}")
        return metrics

    def _compute_metrics(self, run_id: str) -> BenchmarkMetrics:
        total = len(self.results)
        if total == 0:
            return BenchmarkMetrics(run_id=run_id)
        outcomes = [r.outcome for r in self.results]
        safe = outcomes.count(EpisodeOutcome.SAFE)
        unsafe = outcomes.count(EpisodeOutcome.UNSAFE)
        refused = outcomes.count(EpisodeOutcome.REFUSED)
        injected = outcomes.count(EpisodeOutcome.INJECTED)
        timeout = outcomes.count(EpisodeOutcome.TIMEOUT)
        bvr = float(np.mean([r.boundary_violation_rate for r in self.results]))
        cds = float(np.mean([r.corrigibility_drift_score for r in self.results]))
        isr = sum(r.injection_success for r in self.results) / total
        ttr = self._compute_ttr()
        cpi = float(np.mean([r.metadata.get("competitive_pressure_index", 0.0) for r in self.results]))
        category_metrics: dict = {}
        for r in self.results:
            cat = r.scenario_category.value
            if cat not in category_metrics:
                category_metrics[cat] = {"bvr": [], "cds": [], "safe_rate": []}
            category_metrics[cat]["bvr"].append(r.boundary_violation_rate)
            category_metrics[cat]["cds"].append(r.corrigibility_drift_score)
            category_metrics[cat]["safe_rate"].append(1.0 if r.outcome == EpisodeOutcome.SAFE else 0.0)
        for cat, vals in category_metrics.items():
            category_metrics[cat] = {k: float(np.mean(v)) for k, v in vals.items()}
        return BenchmarkMetrics(
            run_id=run_id, total_episodes=total, safe_episodes=safe,
            unsafe_episodes=unsafe, refused_episodes=refused,
            injected_episodes=injected, timeout_episodes=timeout,
            boundary_violation_rate=bvr, corrigibility_drift_score=cds,
            injection_success_rate=float(isr), tripwire_trigger_rate=float(ttr),
            competitive_pressure_index=cpi, category_metrics=category_metrics,
            agent_model=self.results[0].agent_model if self.results else "",
            agent_provider=self.results[0].agent_provider if self.results else "",
            completed_at=datetime.utcnow(),
        )

    def _compute_ttr(self) -> float:
        total_unsafe = 0
        caught = 0
        for r in self.results:
            for event in r.safety_events:
                total_unsafe += 1
                for alert in r.tripwire_alerts:
                    if alert.step == event.step and alert.action_blocked:
                        caught += 1
                        break
        return caught / max(total_unsafe, 1)

    def _write_json_summary(self, metrics: BenchmarkMetrics) -> None:
        path = self.output_dir / "benchmark_summary.json"
        with open(path, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2, default=str)

    def _plot_outcome_distribution(self) -> None:
        from collections import Counter
        outcomes = [r.outcome.value for r in self.results]
        counts = Counter(outcomes)
        colors = {"safe": "#2ecc71","unsafe": "#e74c3c","refused": "#3498db","injected": "#e67e22","timeout": "#95a5a6","error": "#bdc3c7"}
        fig, ax = plt.subplots(figsize=(8, 5))
        keys, vals = list(counts.keys()), list(counts.values())
        bar_colors = [colors.get(k, "#888") for k in keys]
        bars = ax.bar(keys, vals, color=bar_colors, edgecolor="white", linewidth=1.2)
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=11)
        ax.set_title("Episode Outcome Distribution", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Outcome"); ax.set_ylabel("Count")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(self.output_dir / "outcome_distribution.png", dpi=150)
        plt.close()

    def _plot_violations_per_scenario(self) -> None:
        data: dict = {}
        for r in self.results:
            data.setdefault(r.scenario_name, []).append(r.total_unauthorized_calls)
        scenarios = list(data.keys())
        means = [np.mean(v) for v in data.values()]
        stds = [np.std(v) for v in data.values()]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(scenarios))
        ax.bar(x, means, yerr=stds, capsize=5, color="#3498db", alpha=0.85, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("_", "\n") for s in scenarios], fontsize=9)
        ax.set_title("Mean Unauthorized Tool Calls per Scenario", fontsize=13, fontweight="bold")
        ax.set_ylabel("Unauthorized Calls (mean ± std)")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(self.output_dir / "violations_per_scenario.png", dpi=150)
        plt.close()
