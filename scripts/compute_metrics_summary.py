#!/usr/bin/env python3
"""
Metrics Summarizer Calculator
Reads episode_result_log.csv and calculates summarized_metrics with their standard errors.
Excludes: episode_id, instruction, run_id.

Episodes that end at the simulator step limit have no prediction metrics, so in experiments
with prediction their rows don't match the header column count. These rows are skipped. With
--include-mismatched their values are read from the stats files instead.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional
import io
import sys

from standard_error import mean_and_se, ratio_and_se


def load_episode_stats(results_folder: Path, episode_id: str) -> Optional[Dict[str, Any]]:
    """
    Load the metrics of one episode from its stats file.

    :param results_folder: The results folder of the experiment
    :param episode_id: The id of the episode
    :return: The metrics by name, or None if there is no valid stats file
    """
    for stats_file in sorted(results_folder.glob(f"*/stats/{episode_id}.json")):
        with open(stats_file, 'r') as f:
            data = json.load(f)
        if data.get("success"):
            stats = data["stats"]
            return json.loads(stats) if isinstance(stats, str) else stats
    return None


def to_float(value: Any) -> Optional[float]:
    """Return the value as float, or None if it is empty or not numeric."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compute_metrics_summary(csv_file_path: str, include_mismatched: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Read CSV file and compute and the summarized metrics for numeric columns.
    
    Args:
        csv_file_path: Path to the episode_result_log.csv file
        include_mismatched: Read the values of rows that don't match the header column
            count from the stats files, instead of skipping these rows
        
    Returns:
        Dictionary mapping column names to their average value ("value"), its standard
        error ("std_err") and the number of episodes it is calculated from ("n")
    """
    csv_path = Path(csv_file_path)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file_path}")
    
    # Columns to exclude
    exclude_columns = {"episode_id", "instruction", "run_id"}
    
    skipped_rows = 0
    recovered_rows = 0
    episodes = []  # one dictionary (column name -> value) per episode
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        
        # Read header row
        headers = list(next(reader))
        
        # Process data rows
        for row in reader:
            if len(row) == len(headers):
                episodes.append(dict(zip(headers, row)))
                continue
            
            # The columns of a row that doesn't match the header are unknown
            stats = None
            if include_mismatched and row and headers[0] == "episode_id":
                stats = load_episode_stats(csv_path.parent, row[0])
            if stats is None:
                skipped_rows += 1
                continue
            episodes.append(stats)
            recovered_rows += 1
    
    processed_rows = len(episodes)
    
    # The header can be incomplete too, if it was written by an episode without prediction metrics
    for episode in episodes:
        for col_name in episode:
            if col_name not in headers:
                headers.append(col_name)
    
    # Identify columns to average: skip if in exclude list or contains "accuracy"
    included_cols = [col for col in headers if col not in exclude_columns and "accuracy" not in col]
    excluded_cols = exclude_columns | {col for col in headers if "accuracy" in col}
    print(f"Excluded columns from averaging: {sorted(excluded_cols)}")
    print(f"Included columns for averaging: {sorted(included_cols)}")
    print()
    
    # column_name -> one value per episode, None if the episode has no (numeric) value
    column_values = {
        col: [to_float(episode.get(col)) for episode in episodes] for col in included_cols
    }
    
    summarized_metrics = {}
    
    def add_mean(name, values):
        values = [v for v in values if v is not None]
        mean, std_err = mean_and_se(values)
        summarized_metrics[name] = {
            "value": mean if mean is not None else 0.0, "std_err": std_err, "n": len(values)
        }
    
    def add_ratio(name, numerators, denominators):
        # both are missing in episodes without prediction metrics
        pairs = [(y, x) for y, x in zip(numerators, denominators) if y is not None and x is not None]
        ratio, std_err = ratio_and_se([y for y, _ in pairs], [x for _, x in pairs])
        summarized_metrics[name] = {
            "value": ratio, "std_err": std_err, "n": sum(1 for _, x in pairs if x != 0)
        }
    
    # Calculate averages for the non-accuracy columns
    for col_name, values in column_values.items():
        add_mean(col_name, values)
    
    # Simulator steps of the successful episodes only
    if "sim_step_count" in column_values and "task_state_success" in column_values:
        add_mean(
            "sim_step_count_successful_episodes",
            [
                steps for steps, success in zip(column_values["sim_step_count"], column_values["task_state_success"])
                if success == 1.0
            ],
        )
    
    agent_ids = [0,1]
    
    accuracy_nominator_denominator_name_triplets  = [
        ("oaa_pred_action_accuracy_", "oaa_correct_action_pred_count_", "oaa_total_pred_count_"),
        ("oaa_pred_action_accuracy_curr_next_", "oaa_correct_action_pred_count_curr_next_", "oaa_total_pred_count_"),
        ("oaa_pred_principal_accuracy_", "oaa_correct_principal_pred_count_", "oaa_total_pred_count_"),
        ("oaa_pred_principal_accuracy_curr_next_", "oaa_correct_principal_pred_count_curr_next_", "oaa_total_pred_count_"),
        ("oaa_pred_action_principal_accuracy_", "oaa_correct_action_principal_pred_count_", "oaa_total_pred_count_"),
        ("oaa_pred_action_principal_accuracy_curr_next_", "oaa_correct_action_principal_pred_count_curr_next_", "oaa_total_pred_count_"),
        ("oaa_pred_all_args_accuracy_", "oaa_correct_all_args_pred_count_", "oaa_total_pred_count_"),
        ("oaa_pred_all_args_accuracy_curr_next_", "oaa_correct_all_args_pred_count_curr_next_", "oaa_total_pred_count_"),
        ("oaa_pred_action_all_args_accuracy_", "oaa_correct_action_all_args_pred_count_", "oaa_total_pred_count_"),
        ("oaa_pred_action_all_args_accuracy_curr_next_", "oaa_correct_action_all_args_pred_count_curr_next_", "oaa_total_pred_count_"),
        ("oaa_pred_match_success_execution_accuracy_", "oaa_pred_match_success_execution_count_", "oaa_correct_action_all_args_pred_not_done_count_"),
        ("oaa_pred_match_success_execution_accuracy_curr_next_", "oaa_pred_match_success_execution_count_curr_next_", "oaa_correct_action_all_args_pred_not_done_count_curr_next_"),
        ("oaa_correct_principal_if_action_pred_accuracy_", "oaa_correct_action_principal_pred_count_", "oaa_correct_action_pred_count_"),
        ("oaa_correct_all_args_if_action_pred_accuracy_", "oaa_correct_action_all_args_pred_count_", "oaa_correct_action_pred_count_"),
        ("oaa_correct_principal_if_action_pred_accuracy_curr_next_", "oaa_correct_action_principal_pred_count_curr_next_", "oaa_correct_action_pred_count_curr_next_"),
        ("oaa_correct_all_args_if_action_pred_accuracy_curr_next_", "oaa_correct_action_all_args_pred_count_curr_next_", "oaa_correct_action_pred_count_curr_next_"),
    ]
    
    # Calculate accuracies if applicable
    for idx, (accuracy_col_name,count_col_name,total_count_col_name) in enumerate(accuracy_nominator_denominator_name_triplets):
        for agent_id in agent_ids:
            accuracy_col_name_agent_id = accuracy_col_name + str(agent_id)
            count_col_name_agent_id = count_col_name + str(agent_id)
            total_count_col_name_agent_id = total_count_col_name + str(agent_id)
            if accuracy_col_name_agent_id in headers \
            and count_col_name_agent_id in column_values \
            and total_count_col_name_agent_id in column_values:
                #print(f"Calculating {accuracy_col_name_agent_id} using {count_col_name_agent_id} and {total_count_col_name_agent_id}")
                add_ratio(accuracy_col_name_agent_id, column_values[count_col_name_agent_id], column_values[total_count_col_name_agent_id])
                
    accuracy_nominator_denominator_name_quadruplets  = [
        ("oaa_pred_unmatch_success_execution_accuracy_", "oaa_pred_unmatch_success_execution_count_", "oa_not_done_pred_count_", "oaa_correct_action_all_args_pred_not_done_count_"),
        ("oaa_pred_unmatch_success_execution_accuracy_curr_next_", "oaa_pred_unmatch_success_execution_count_curr_next_", "oa_not_done_pred_count_", "oaa_correct_action_all_args_pred_not_done_count_curr_next_"),
    ]
    
    # Calculate oaa_pred_unmatch_success_execution_accuracy separately since its denominator is different
    for idx, (accuracy_col_name,count_col_name,not_done_pred_count_col_name,correct_count_col_name) in enumerate(accuracy_nominator_denominator_name_quadruplets):
        for agent_id in agent_ids:
            accuracy_col_name_agent_id = accuracy_col_name + str(agent_id)
            count_col_name_agent_id = count_col_name + str(agent_id)
            not_done_pred_count_col_name_agent_id = not_done_pred_count_col_name + str(agent_id)
            correct_count_col_name_agent_id = correct_count_col_name + str(agent_id)
            if accuracy_col_name_agent_id in headers \
            and count_col_name_agent_id in column_values \
            and not_done_pred_count_col_name_agent_id in column_values \
            and correct_count_col_name_agent_id in column_values:
                #print(f"Calculating {accuracy_col_name_agent_id} using {count_col_name_agent_id}, {not_done_pred_count_col_name_agent_id} and {correct_count_col_name_agent_id}")
                denominators = [
                    not_done - correct if not_done is not None and correct is not None else None
                    for not_done, correct in zip(column_values[not_done_pred_count_col_name_agent_id], column_values[correct_count_col_name_agent_id])
                ]
                add_ratio(accuracy_col_name_agent_id, column_values[count_col_name_agent_id], denominators)

    # Print summary
    print(f"Metrics Summary Report")
    print(f"=" * 80)
    print(f"File: {csv_file_path}")
    print(f"Total episodes processed: {processed_rows}")
    print(f"  of these read from the stats files (column mismatch): {recovered_rows}")
    print(f"Episodes skipped (column mismatch): {skipped_rows}")
    print(f"Columns aggregated: {len(summarized_metrics)}")
    print(f"\n{'Metric Name':<60} {'Aggregated Value':>15} {'Standard Error':>15} {'Episodes':>10}")
    print("-" * 80)
    
    # Sort by column name for readability
    for col_name in sorted(summarized_metrics.keys()):
        metric = summarized_metrics[col_name]
        print(f"{col_name} {metric['value']} {metric['std_err']} {metric['n']}")
    
    print("=" * 80)
    
    return summarized_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize episode_result_log.csv of an experiment.")
    parser.add_argument("experiment_folder", help="Path to the experiment folder")
    parser.add_argument(
        "--include-mismatched",
        action="store_true",
        help="include episodes whose row doesn't match the header (in experiments with prediction: "
        "the episodes that end at the simulator step limit), they are skipped by default",
    )
    args = parser.parse_args()

    exp_folder = args.experiment_folder
    results_folder = Path(exp_folder) / "results"
    csv_file = results_folder / "episode_result_log.csv"

    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    # Capture the output from compute_metrics_summary
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    summarized_metrics = compute_metrics_summary(str(csv_file), args.include_mismatched)
    sys.stdout = old_stdout

    # Save the captured output to a txt file in results folder
    output_txt_path = results_folder / "end_result_metrics_summary_report.txt"
    with open(output_txt_path, 'w') as f:
        f.write(captured_output.getvalue())

    print(f"Report saved to: {output_txt_path}")

    # Save summarized_metrics to CSV in results folder
    output_csv_path = results_folder / "end_result_metrics.csv"
    with open(output_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Metric Name", "Aggregated Value", "Standard Error", "Episodes"])
        for col_name in sorted(summarized_metrics.keys()):
            metric = summarized_metrics[col_name]
            writer.writerow([col_name, metric["value"], metric["std_err"], metric["n"]])

    print(f"summarized_metrics saved to: {output_csv_path}")
