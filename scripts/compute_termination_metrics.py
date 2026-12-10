#!/usr/bin/env python3
"""
How the LLM outputs and episodes of an experiment end.

Caps: how often
    - an LLM output reaches the token cap (max_tokens)
    - an episode reaches the simulator step cap (max_episode_steps)
    - an agent reaches the cap of its replanning steps (replanning_threshold), after which the
      planner is stopped as if the agent had finished

Finish order: how often each agent finishes first, and the simulator steps spent before and
after that point (simulator steps only for the successful episodes).

The caps are read from the config.yaml of the experiment. An LLM output counts as cut off by the
token cap if it has no complete action at its end: with constrained generation every other output
ends with one. The outputs are read from the traces.

Episodes without a valid result (stats file with "success": false) are not included, they are
listed by their error. Note that the planners that predict the other agent's action fail with an
IndexError on an output that is cut off, so these outputs appear there instead.

Standard errors are clustered by episode.

Usage:
    python scripts/compute_termination_metrics.py <experiment_folder> [--dataset val] [--workers 8]
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from standard_error import mean_and_se, ratio_and_se

AGENTS = ["0", "1"]
# The planner appends the stopword to every output in the trace
STOPWORD = "\nAssigned!"
WORLD_GRAPH_END = "-" * 37 + "\n"
# Last line of a complete output, e.g. "My next action: Pick[cushion_1]" or "Pick[cushion_1]"
COMPLETE_ACTION = re.compile(r"\n[^\n]*\w+\[[^\n]*\]\s*$")
COMPLETE_ACTION_ONLY = re.compile(r"^\s*\w+\[[^\n]*\]\s*$")


def load_caps(results_dir: Path) -> Dict[str, Any]:
    """
    Read the caps from the saved config of the experiment.

    :param results_dir: The results folder of the dataset
    :return: max_episode_steps, and per agent max_tokens, replanning_threshold and
             constrained_generation
    """
    config_file = results_dir / "config.yaml"
    if not config_file.exists():
        sys.exit(f"Error: config not found: {config_file}")
    with open(config_file) as f:
        config = yaml.safe_load(f)
    caps = {
        "max_episode_steps": config["habitat"]["environment"]["max_episode_steps"],
        "max_tokens": {},
        "replanning_threshold": {},
        "constrained_generation": {},
    }
    for agent in config["evaluation"]["agents"].values():
        plan_config = agent["planner"]["plan_config"]
        uid = str(agent["uid"])
        caps["max_tokens"][uid] = plan_config["llm"]["generation_params"]["max_tokens"]
        caps["replanning_threshold"][uid] = plan_config["replanning_threshold"]
        caps["constrained_generation"][uid] = plan_config.get("constrained_generation", False)
    return caps


def read_outputs(trace_file: Path) -> List[str]:
    """Return the LLM outputs of one agent in one episode."""
    chunks = trace_file.read_text(errors="replace").split(STOPWORD)
    # every chunk ends with an output, the text after the last stopword contains none
    return [chunk.rsplit(WORLD_GRAPH_END, 1)[-1] for chunk in chunks[:-1]]


def is_cut_off(output: str) -> bool:
    """True if the output doesn't end with a complete action."""
    return not (COMPLETE_ACTION.search(output) or COMPLETE_ACTION_ONLY.search(output))


def process_episode(results_dir: str, episode_id: str) -> Dict[str, Any]:
    """
    Collect what is needed of one episode.

    :param results_dir: The results folder of the dataset
    :param episode_id: The id of the episode
    :return: Values of the episode, or its error if it has no valid result
    """
    results = Path(results_dir)
    with open(results / "stats" / f"{episode_id}.json") as f:
        stats = json.load(f)
    if not stats.get("success"):
        lines = str(stats.get("info", "")).strip().splitlines()
        return {"episode_id": episode_id, "error": lines[-1] if lines else "unknown"}
    stats = json.loads(stats["stats"]) if isinstance(stats["stats"], str) else stats["stats"]

    with open(results / "planner-log" / f"planner-log-episode_{episode_id}_0.json") as f:
        steps = json.load(f)["steps"]
    last = steps[-1]

    # simulator step at which each agent is done for the first time
    finished_at: Dict[str, Optional[float]] = {agent: None for agent in AGENTS}
    finished_index: Dict[str, Optional[int]] = {agent: None for agent in AGENTS}
    for index, step in enumerate(steps):
        for agent in AGENTS:
            if finished_index[agent] is None and step.get("is_done", {}).get(agent):
                finished_at[agent] = step["sim_step_count"]
                finished_index[agent] = index

    outputs, cut_off = {}, {}
    for agent in AGENTS:
        trace = results / "traces" / agent / f"trace-episode_{episode_id}_0-{agent}.txt"
        texts = read_outputs(trace) if trace.exists() else []
        outputs[agent] = len(texts)
        cut_off[agent] = sum(is_cut_off(text) for text in texts)

    return {
        "episode_id": episode_id,
        "success": float(stats["task_state_success"]) == 1.0,
        "sim_steps": last["sim_step_count"],
        "total_steps": last["total_step_count"],
        "replans": {agent: last["replanning_count"][agent] for agent in AGENTS},
        "finished_at": finished_at,
        "finished_index": finished_index,
        "outputs": outputs,
        "cut_off": cut_off,
    }


def first_to_finish(episode: Dict[str, Any]) -> str:
    """Return "agent_0", "agent_1", "same_step" or "none"."""
    index_0, index_1 = (episode["finished_index"][agent] for agent in AGENTS)
    if index_0 is None and index_1 is None:
        return "none"
    if index_0 == index_1:
        return "same_step"
    if index_1 is None or (index_0 is not None and index_0 < index_1):
        return "agent_0"
    return "agent_1"


class Report:
    """Collects the metrics as rows."""

    def __init__(self):
        self.rows: List[Dict[str, Any]] = []

    def add(self, metric, value, std_err=None, count=None, n=None):
        self.rows.append({"metric": metric, "value": value, "std_err": std_err, "count": count, "n": n})

    def add_rate(self, metric, flags):
        """Share of the episodes for which the flag is true."""
        flags = [float(flag) for flag in flags]
        rate, std_err = mean_and_se(flags)
        self.add(metric, rate, std_err, int(sum(flags)), len(flags))

    def add_mean(self, metric, values):
        mean, std_err = mean_and_se(values)
        self.add(metric, mean, std_err, None, len(values))

    def add_ratio(self, metric, numerators, denominators):
        ratio, std_err = ratio_and_se(numerators, denominators)
        self.add(metric, ratio, std_err, sum(numerators), sum(denominators))


def compute_report(episodes: List[Dict[str, Any]], caps: Dict[str, Any]) -> Report:
    """
    Calculate all metrics.

    :param episodes: Results of process_episode, only of the episodes with a valid result
    :param caps: Result of load_caps
    :return: The metrics with standard errors
    """
    report = Report()

    # Token cap: rate of LLM outputs
    for agent in AGENTS:
        report.add_ratio(
            f"outputs_at_token_cap_agent_{agent}",
            [e["cut_off"][agent] for e in episodes],
            [e["outputs"][agent] for e in episodes],
        )
    report.add_ratio(
        "outputs_at_token_cap",
        [sum(e["cut_off"].values()) for e in episodes],
        [sum(e["outputs"].values()) for e in episodes],
    )

    # Caps: rates of episodes
    def token_cap(e):
        return any(e["cut_off"].values())

    def step_cap(e):
        # the episode is stopped although not all agents are done
        return e["total_steps"] > caps["max_episode_steps"] and any(
            e["finished_index"][agent] is None for agent in AGENTS
        )

    def replan_cap(e, agent):
        # the planner is stopped at the replanning step after the threshold
        return e["replans"][agent] > caps["replanning_threshold"][agent]

    def any_replan_cap(e):
        return any(replan_cap(e, agent) for agent in AGENTS)

    report.add_rate("episodes_with_output_at_token_cap", [token_cap(e) for e in episodes])
    report.add_rate("episodes_at_step_cap", [step_cap(e) for e in episodes])
    report.add_rate("episodes_at_token_or_step_cap", [token_cap(e) or step_cap(e) for e in episodes])
    for agent in AGENTS:
        report.add_rate(f"episodes_at_replanning_cap_agent_{agent}", [replan_cap(e, agent) for e in episodes])
    report.add_rate("episodes_at_replanning_cap", [any_replan_cap(e) for e in episodes])
    report.add_rate(
        "episodes_at_any_cap", [token_cap(e) or step_cap(e) or any_replan_cap(e) for e in episodes]
    )

    # Finish order, for all and for the successful episodes
    successful = [e for e in episodes if e["success"]]
    for name, subset in (("", episodes), ("_successful_episodes", successful)):
        for who in ("agent_0", "agent_1", "same_step", "none"):
            report.add_rate(f"first_to_finish_{who}{name}", [first_to_finish(e) == who for e in subset])
        # the first to finish didn't decide to finish, but was stopped by the replanning cap
        report.add_rate(
            f"first_to_finish_by_replanning_cap{name}",
            [
                any(first_to_finish(e) in (f"agent_{agent}", "same_step") and replan_cap(e, agent) for agent in AGENTS)
                for e in subset
            ],
        )

    # Simulator steps of the successful episodes
    report.add_mean("sim_steps_successful_episodes", [e["sim_steps"] for e in successful])
    groups = {
        "": ("agent_0", "agent_1", "same_step"),
        "_if_agent_0_first": ("agent_0",),
        "_if_agent_1_first": ("agent_1",),
    }
    for name, who in groups.items():
        subset = [e for e in successful if first_to_finish(e) in who]
        before = [min(s for s in e["finished_at"].values() if s is not None) for e in subset]
        after = [e["sim_steps"] - b for e, b in zip(subset, before)]
        report.add_mean(f"sim_steps_before_first_finish{name}", before)
        report.add_mean(f"sim_steps_after_first_finish{name}", after)
        report.add_ratio(f"share_of_sim_steps_after_first_finish{name}", after, [e["sim_steps"] for e in subset])
    return report


def format_value(value: Any) -> str:
    return "-" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Count reached caps and compute the finish order of the agents.")
    parser.add_argument("experiment_folder", help="Path to the experiment folder")
    parser.add_argument("--dataset", default="val", help="Name of the dataset")
    parser.add_argument("--workers", type=int, default=8, help="Number of processes")
    args = parser.parse_args()

    results = Path(args.experiment_folder) / "results"
    results_dir = results / f"{args.dataset}.json.gz"
    caps = load_caps(results_dir)
    if not all(caps["constrained_generation"].values()):
        print("Warning: without constrained generation an output without a complete action is not "
              "necessarily cut off by the token cap")

    episode_ids = sorted((f.stem for f in (results_dir / "stats").glob("*.json")), key=int)
    if not episode_ids:
        sys.exit(f"Error: no stats files in {results_dir / 'stats'}")
    print(f"Processing {len(episode_ids)} episodes...")
    with ProcessPoolExecutor(args.workers) as pool:
        processed = list(
            pool.map(process_episode, [str(results_dir)] * len(episode_ids), episode_ids, chunksize=4)
        )

    episodes = [e for e in processed if "error" not in e]
    failed = [e for e in processed if "error" in e]
    errors = Counter(e["error"][:120] for e in failed)

    # every replanning step is one LLM output, so the numbers have to be the same
    mismatched = [
        e["episode_id"] for e in episodes if any(e["outputs"][agent] != e["replans"][agent] for agent in AGENTS)
    ]
    if mismatched:
        print(f"Warning: outputs in the trace and replanning steps differ in {len(mismatched)} episodes, "
              f"e.g. {mismatched[:5]}; the number of outputs at the token cap may be wrong")

    report = compute_report(episodes, caps)

    print(f"\nCaps: {caps}")
    print(f"Episodes with a valid result: {len(episodes)}, without: {len(failed)}")
    for error, count in errors.most_common():
        print(f"  {count} x {error}")
    print(f"\n{'Metric':<58} {'Value':>12} {'Std. error':>12} {'Count':>8} {'N':>8}")
    print("-" * 102)
    for row in report.rows:
        print(f"{row['metric']:<58} " + " ".join(
            f"{format_value(row[key]):>{width}}" for key, width in (("value", 12), ("std_err", 12), ("count", 8), ("n", 8))
        ))

    json_path = results / "termination_metrics.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "caps": caps,
                "episodes_valid": len(episodes),
                "episodes_failed": len(failed),
                "failed_episodes": {e["episode_id"]: e["error"] for e in failed},
                "episodes_with_unexpected_number_of_outputs": mismatched,
                "metrics": report.rows,
            },
            f,
            indent=2,
        )
    csv_path = results / "termination_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value", "std_err", "count", "n"])
        writer.writeheader()
        writer.writerows(report.rows)
    print(f"\nResults saved to: {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
