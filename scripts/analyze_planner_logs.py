#!/usr/bin/env python3
"""
Script to analyze planner logs and count successful/failed action executions per agent.

This script reads planner logs from:
    <experiment_folder>/results/val.json.gz/planner-log/<logs>

And counts:
    - Successful action executions (for each agent)
    - Failed action executions (for each agent)
    - Total replanning count (for each agent)

Rates and per-episode means are reported with their standard errors (clustered by episode).
"""

import argparse
import json
import os
import sys
import csv
from pathlib import Path

from standard_error import mean_and_se, ratio_and_se

# Counts that are also reported as mean per episode
PER_EPISODE_METRICS = [
    "total_executions",
    "successful_executions",
    "failed_executions",
    "total_replanning_count",
    "replanning_count_after_other_agent_is_done",
]


def analyze_planner_logs(experiment_folder, only_if_other_agent_finished=False):
    """
    Analyze all planner logs in the experiment folder.
    
    Args:
        experiment_folder: Path to the experiment folder (can be relative or absolute)
        only_if_other_agent_finished: If the other agent never finishes (the episode ends at
            the simulator step limit), count no replanning steps after the other agent is done.
            By default all replanning steps of such an episode are counted.
    
    Returns:
        dict: Statistics for each agent
    """
    # Convert to absolute path
    exp_path = Path(experiment_folder).resolve()
    logs_dir = exp_path / "results" / "val.json.gz" / "planner-log"
    
    if not logs_dir.exists():
        print(f"Error: Logs directory not found: {logs_dir}")
        sys.exit(1)
    
    # Find all JSON log files
    log_files = sorted(logs_dir.glob("*.json"))
    
    if not log_files:
        print(f"No log files found in: {logs_dir}")
        sys.exit(1)
    
    print(f"Found {len(log_files)} log files")
    
    # Statistics per agent, one value per episode
    per_episode = {
        agent_id: {
            "successful_executions": [],
            "failed_executions": [],
            "total_replanning_count": [],
            "replanning_count_after_other_agent_is_done": [],
        }
        for agent_id in ["0", "1"]
    }
    
    # Process each log file
    for log_file in log_files:
        try:
            print(f"Processing log file: {log_file.name}")
            with open(log_file, 'r') as f:
                data = json.load(f)
            
            if "steps" not in data:
                print(f"Warning: No 'steps' key in {log_file.name}")
                continue
            
            replanning_count_0 = data["steps"][-1]["replanning_count"]["0"]
            replanning_count_1 = data["steps"][-1]["replanning_count"]["1"]
            
            # These values are kept, if the other agent never finishes
            replanning_count_when_oa_is_done_0 = replanning_count_0 if only_if_other_agent_finished else 0
            replanning_count_when_oa_is_done_1 = replanning_count_1 if only_if_other_agent_finished else 0
            
            successful_executions = {"0": 0, "1": 0}
            failed_executions = {"0": 0, "1": 0}

            # Track when each agent finishes to count the other agent's replanning steps after that point
            agent_0_done = False
            agent_1_done = False

            # Process each step
            for step in data["steps"]:
                is_done = step.get("is_done", {})
                responses = step.get("responses", {})
                replanning_count = step.get("replanning_count", {})
                
                # Check if agent 0 just finished (transition from False to True)
                if not agent_0_done and is_done.get("0"):
                    agent_0_done = True
                    replanning_count_when_oa_is_done_1 = replanning_count.get("1", 0)

                # Check if agent 1 just finished (transition from False to True)
                if not agent_1_done and is_done.get("1"):
                    agent_1_done = True
                    replanning_count_when_oa_is_done_0 = replanning_count.get("0", 0)
                    
                for agent_id in ["0", "1"]:
                    response = responses.get(agent_id, "")
                    
                    # Classify as success or failure based on response content
                    if response:
                        response_lower = response.lower()
                        if "success" in response_lower:
                            successful_executions[agent_id] += 1
                        else:
                            failed_executions[agent_id] += 1

            for agent_id in ["0", "1"]:
                per_episode[agent_id]["successful_executions"].append(successful_executions[agent_id])
                per_episode[agent_id]["failed_executions"].append(failed_executions[agent_id])
            per_episode["0"]["total_replanning_count"].append(replanning_count_0)
            per_episode["1"]["total_replanning_count"].append(replanning_count_1)
            per_episode["0"]["replanning_count_after_other_agent_is_done"].append(replanning_count_0 - replanning_count_when_oa_is_done_0)
            per_episode["1"]["replanning_count_after_other_agent_is_done"].append(replanning_count_1 - replanning_count_when_oa_is_done_1)

        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse JSON in {log_file.name}: {e}")
        except Exception as e:
            print(f"Warning: Error processing {log_file.name}: {e}")
    
    return {agent_id: summarize_agent(values) for agent_id, values in per_episode.items()}


def summarize_agent(values):
    """
    Aggregate the per-episode values of one agent.
    
    Args:
        values: Metric name -> list with one value per episode
    
    Returns:
        dict: Totals, and means per episode and rates with their standard errors
    """
    successful = values["successful_executions"]
    failed = values["failed_executions"]
    replans = values["total_replanning_count"]
    replans_after = values["replanning_count_after_other_agent_is_done"]
    executions = [s + f for s, f in zip(successful, failed)]
    
    stats = {name: sum(v) for name, v in values.items()}
    stats["episodes_processed"] = len(successful)
    stats["total_executions"] = sum(executions)
    stats["success_rate"], stats["success_rate_se"] = ratio_and_se(successful, executions)
    stats["extra_steps_rate"], stats["extra_steps_rate_se"] = ratio_and_se(replans_after, replans)
    for name, v in {**values, "total_executions": executions}.items():
        stats[f"{name}_mean"], stats[f"{name}_se"] = mean_and_se(v)
    return stats


def percent(value):
    """Format a rate as percentage, empty if it doesn't exist."""
    return "" if value is None else f"{100 * value:.2f}"


def number(value):
    """Format a mean or standard error, empty if it doesn't exist."""
    return "" if value is None else f"{value:.4f}"


def print_results(agent_stats):
    """Print the analysis results in a formatted table."""
    print("\n" + "="*80)
    print("PLANNER LOG ANALYSIS RESULTS")
    print("="*80)
    
    for agent_id in ["0", "1"]:
        stats = agent_stats[agent_id]
        print(f"\nAgent {agent_id}:")
        print(f"  Episodes processed:        {stats['episodes_processed']}")
        print(f"  Total action executions:   {stats['total_executions']}")
        print(f"  Successful executions:     {stats['successful_executions']}")
        print(f"  Failed executions:         {stats['failed_executions']}")
        print(f"  Success rate:              {percent(stats['success_rate'])}% (SE {percent(stats['success_rate_se'])})")
        print(f"  Total replanning steps:    {stats['total_replanning_count']}")
        print(f"  Replanning steps after other agent is done: {stats['replanning_count_after_other_agent_is_done']}")
        print(f"  Extra steps rate after other agent is done: {percent(stats['extra_steps_rate'])}% (SE {percent(stats['extra_steps_rate_se'])})")
        print("  Mean per episode (SE):")
        for name in PER_EPISODE_METRICS:
            print(f"    {name}: {number(stats[f'{name}_mean'])} ({number(stats[f'{name}_se'])})")
    print("\n" + "="*80)
    
    # Summary comparison
    print("\nCOMPARISON:")
    for agent_id in ["0", "1"]:
        stats = agent_stats[agent_id]
        print(f"Agent {agent_id} success rate: {percent(stats['success_rate'])}% (SE {percent(stats['success_rate_se'])})")
    print("="*80 + "\n")


def save_results_to_csv(agent_stats, output_file):
    """Save the analysis results to a CSV file."""
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = [
            'agent_id',
            'episodes_processed',
            'total_action_executions',
            'successful_executions',
            'failed_executions',
            'success_rate_%',
            'total_replanning_steps',
            'replanning_steps_after_other_agent_done',
            'extra_steps_rate_after_other_agent_done_%',
            'success_rate_se_%',
            'extra_steps_rate_after_other_agent_done_se_%',
        ]
        for name in PER_EPISODE_METRICS:
            fieldnames += [f'{name}_per_episode_mean', f'{name}_per_episode_se']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for agent_id in ["0", "1"]:
            stats = agent_stats[agent_id]
            writer.writerow({
                'agent_id': agent_id,
                'episodes_processed': stats['episodes_processed'],
                'total_action_executions': stats['total_executions'],
                'successful_executions': stats['successful_executions'],
                'failed_executions': stats['failed_executions'],
                'success_rate_%': percent(stats['success_rate']),
                'total_replanning_steps': stats['total_replanning_count'],
                'replanning_steps_after_other_agent_done': stats['replanning_count_after_other_agent_is_done'],
                'extra_steps_rate_after_other_agent_done_%': percent(stats['extra_steps_rate']),
                'success_rate_se_%': percent(stats['success_rate_se']),
                'extra_steps_rate_after_other_agent_done_se_%': percent(stats['extra_steps_rate_se']),
                **{
                    f'{name}_per_episode_{kind}': number(stats[f'{name}_{kind}'])
                    for name in PER_EPISODE_METRICS for kind in ('mean', 'se')
                },
            })


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Analyze the planner logs of an experiment.")
    parser.add_argument("experiment_folder", help="Path to the experiment folder, e.g. ./outputs/my_experiment")
    parser.add_argument("output_csv", nargs="?", help="Output CSV file (default: in the results folder)")
    parser.add_argument(
        "--only-if-other-agent-finished",
        action="store_true",
        help="don't count replanning steps as done after the other agent finished, if it never finished",
    )
    args = parser.parse_args()
    experiment_folder = args.experiment_folder
    
    # Set default output CSV path in experiment folder's results directory
    exp_path = Path(experiment_folder).resolve()
    default_csv = exp_path / "results" / "successfull_rate_and_extra_replans.csv"
    
    # Optional: output CSV file (can override the default)
    output_csv = args.output_csv or str(default_csv)
    
    print(f"Analyzing planner logs in: {experiment_folder}")
    
    agent_stats = analyze_planner_logs(experiment_folder, args.only_if_other_agent_finished)
    print_results(agent_stats)
    
    # Save results to CSV
    save_results_to_csv(agent_stats, output_csv)
    print(f"Results saved to: {output_csv}")


if __name__ == "__main__":
    main()
