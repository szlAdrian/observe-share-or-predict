#!/usr/bin/env python
"""
Script to evaluate the OANA predictions

Usage:
    python oana_pred_eval.py <relative_path_to_experiment_folder>

Every score is reported for all predictions and separately for the predictions made
before and after the partner (the other agent) finished. A prediction counts as "after",
if the partner is done at the step of the prediction, then the label is always Done (the
evaluation runner uses the same definition in oa_not_done_pred_count).

Two ways of matching are reported:
    - without prefix: instance ids are stripped from all arguments of predictions and labels
    - "strict_": the matches logged by the evaluation runner (preds_match), where only the
      object names of the labels are replaced by their class

Standard errors are clustered by episode. Episodes that end at the simulator step limit have
no logged predictions and labels, they are counted as invalid log files.
"""

import json
import re
import sys
import csv
from pathlib import Path
from typing import List, Dict, Any

from standard_error import ratio_and_se

# Actions whose first argument is not an object instance id and should be left untouched.
ACTIONS_WITHOUT_OBJECT_ID = {"Explore", "Wait", "Done", "Close", "Navigate", "Open"}


def strip_object_instance_id(action: List[Any]) -> List[Any]:
    """
    Strip the trailing instance suffix (e.g. "_1") from the first (principal)
    argument of an action, e.g. "candle_holder_1, on, table_10, None, None"
    becomes "candle_holder, on, table_10, None, None".

    Actions in ACTIONS_WITHOUT_OBJECT_ID are returned unchanged, since their
    first argument is not an object instance id (e.g. a room name).

    :param action: A [action_name, action_args, ...] prediction entry
    :return: The action with its principal argument's instance id stripped
    """
    if not action or action[0] in ACTIONS_WITHOUT_OBJECT_ID:
        return action

    action_name, action_args, *rest = action
    if not action_args:
        return action

    parts = action_args.split(',', 1)
    principal_arg = re.sub(r'_\d+$', '', parts[0].strip())
    new_args = principal_arg if len(parts) == 1 else f"{principal_arg},{parts[1]}"

    return [action_name, new_args, *rest]


def strip_all_instance_ids(action: List[Any]) -> List[Any]:
    """
    Strip trailing instance suffixes (e.g. "_1", "_10") from every argument of
    an action, regardless of action type, e.g.
    "candle_holder_1, on, table_10, None, None"
    becomes "candle_holder, on, table, None, None".

    :param action: A [action_name, action_args, ...] prediction entry
    :return: The action with instance ids stripped from all arguments
    """
    if not action:
        return action

    action_name, action_args, *rest = action
    if not action_args:
        return action

    stripped_args = ', '.join(
        re.sub(r'_\d+$', '', arg.strip()) for arg in action_args.split(',')
    )
    return [action_name, stripped_args, *rest]


def get_first_argument(action_args: str) -> str:
    """
    Returns the first argument of the action arguments string.
        
    :param action_args: The input string containing arguments (comma-separated)
    :return: The first argument (substring before the first comma, or the whole string if no comma exists)
        Returns None if input is None
    """
    if action_args is None:
        return None
    
    if ',' in action_args:
        return action_args.split(',')[0]
    else:
        return action_args


# When the prediction is made, relative to the partner's end
PHASES = ["all", "before_partner_done", "after_partner_done"]

# Metrics calculated here, with the description used in the printed report
METRICS = {
    'current_next_matches_all': 'Matches with Current/Next (Action + All Args)',
    'next_matches_all': 'Matches with Next (Action + All Args)',
    'current_next_matches_action_types': 'Matches with Current/Next (Action Type Only)',
    'next_matches_action_types': 'Matches with Next (Action Type Only)',
    'current_next_matches_principal': 'Matches with Current/Next (Principal Arg Only)',
    'next_matches_principal': 'Matches with Next (Principal Arg Only)',
    'current_next_matches_action_types_principal': 'Matches with Current/Next (Action Type + Principal Arg)',
    'next_matches_action_types_principal': 'Matches with Next (Action Type + Principal Arg)',
    'current_next_matches_args_only': 'Matches with Current/Next (Args Only)',
    'next_matches_args_only': 'Matches with Next (Args Only)',
}

# The same metrics in the matches logged by the evaluation runner
STRICT_METRICS = {
    'strict_current_next_matches_all': 'action_all_args_match_curr_next',
    'strict_next_matches_all': 'action_all_args_match',
    'strict_current_next_matches_action_types': 'action_match_curr_next',
    'strict_next_matches_action_types': 'action_match_next',
    'strict_current_next_matches_principal': 'principal_match_curr_next',
    'strict_next_matches_principal': 'principal_match_next',
    'strict_current_next_matches_action_types_principal': 'action_principal_match_curr_next',
    'strict_next_matches_action_types_principal': 'action_principal_match',
    'strict_current_next_matches_args_only': 'all_args_match_curr_next',
    'strict_next_matches_args_only': 'all_args_match',
}
ALL_METRICS = [*METRICS, *STRICT_METRICS]

# Conditional accuracies: among the predictions with the correct action type, the share that
# also has the correct principal parameter / all parameters (numerator, denominator metric)
CONDITIONAL_METRICS = {
    f'{prefix}_principal_given_type': (f'{prefix}_matches_action_types_principal', f'{prefix}_matches_action_types')
    for prefix in ('current_next', 'next', 'strict_current_next', 'strict_next')
}
CONDITIONAL_METRICS.update({
    f'{prefix}_all_given_type': (f'{prefix}_matches_all', f'{prefix}_matches_action_types')
    for prefix in ('current_next', 'next', 'strict_current_next', 'strict_next')
})


def compare_predictions_for_agent(log_data: Dict[str, Any], agent_id: str) -> Dict[str, Any]:
    """
    Compare predictions with actual action classes for a specific agent.
    
    Args:
        log_data: The data of a planner-last-step-log, with "oaa_preds_and_labels"
        agent_id: Agent ID ("0" or "1")
    
    Returns:
        For every prediction: whether the partner is done ("partner_done"), and for every
        metric whether the prediction matches. None if there is no data for the agent.
    """
    preds_and_labels = log_data['oaa_preds_and_labels']
    if agent_id not in preds_and_labels:
        return None
    
    agent_data = preds_and_labels[agent_id]
    pred = [strip_all_instance_ids(p) for p in agent_data.get('pred', [])]
    #pred = [strip_object_instance_id(p) for p in agent_data.get('pred', [])]  # Strip instance IDs from principal arguments
    oa_current_action_obj_class = [strip_all_instance_ids(a) for a in agent_data.get('oa_current_action_obj_class', [])]
    oa_next_action_obj_class = [strip_all_instance_ids(a) for a in agent_data.get('oa_next_action_obj_class', [])]
    print('------------------------------------')
    print(f"Agent {agent_id} predictions (stripped): {pred}")
    print(f"Agent {agent_id} current action classes (stripped): {oa_current_action_obj_class}")
    print(f"Agent {agent_id} next action classes (stripped): {oa_next_action_obj_class}")
    print('------------------------------------')
    
    matches = {metric: [] for metric in METRICS}
    partner_done = []
    
    # Compare principal action parameters in pred with oa_current_action_obj_class and oa_next_action_obj_class
    for pred_oaa, current_oaa, next_oaa in zip(pred, oa_current_action_obj_class, oa_next_action_obj_class):
        # The current action of the partner is Done only if the partner is done
        partner_done.append(current_oaa[0] == "Done")
        
        pred_principal = get_first_argument(pred_oaa[1])
        for label, label_oaa in (('current', current_oaa), ('next', next_oaa)):
            same_type = pred_oaa[0] == label_oaa[0]
            same_principal = pred_principal == get_first_argument(label_oaa[1])
            match = {
                # Compare action and all arguments of the action
                'matches_all': pred_oaa == label_oaa,
                # Compare only action types
                'matches_action_types': same_type,
                # Compare only principal argument of the action
                'matches_principal': same_principal,
                # Compare action types and principal argument of the action
                'matches_action_types_principal': same_type and same_principal,
                # Compare all arguments of the action ignoring the action type
                'matches_args_only': pred_oaa[1] == label_oaa[1],
            }
            for name, value in match.items():
                if label == 'current':
                    matches[f'current_next_{name}'].append(value)
                else:
                    matches[f'next_{name}'].append(value)
                    matches[f'current_next_{name}'][-1] = matches[f'current_next_{name}'][-1] or value
    
    # Matches logged by the evaluation runner
    for metric, logged_name in STRICT_METRICS.items():
        logged = log_data.get('preds_match', {}).get(agent_id, {}).get(logged_name, [])
        # one value for every prediction, otherwise they can't be assigned to the predictions
        matches[metric] = logged if len(logged) == len(partner_done) else None
    
    return {'partner_done': partner_done, 'matches': matches}


def count_matches(comparison: Dict[str, Any], phase: str) -> Dict[str, Any]:
    """
    Count the matches of one agent in one episode.
    
    Args:
        comparison: Result of compare_predictions_for_agent
        phase: One of PHASES
    
    Returns:
        The number of predictions ("total_predictions") and the number of matches per metric
        (None if a metric is not available), only for the predictions of the given phase
    """
    selected = [
        phase == "all" or done == (phase == "after_partner_done") for done in comparison['partner_done']
    ]
    counts = {'total_predictions': sum(selected)}
    for metric in ALL_METRICS:
        values = comparison['matches'][metric]
        counts[metric] = None if values is None else sum(v for v, use in zip(values, selected) if use)
    return counts


def summarize(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Sum the counts of all episodes and calculate accuracies with standard errors.
    
    Args:
        episodes: Results of count_matches, one per episode
    
    Returns:
        Counts, accuracies and standard errors of the accuracies (clustered by episode)
    """
    result = {'total_predictions': sum(e['total_predictions'] for e in episodes)}
    result['episodes_with_predictions'] = sum(1 for e in episodes if e['total_predictions'] > 0)
    for metric in ALL_METRICS:
        available = [e for e in episodes if e[metric] is not None]
        if metric in STRICT_METRICS and not available:
            continue
        result[f'{metric}_count'] = sum(e[metric] for e in available)
        accuracy, std_err = ratio_and_se(
            [e[metric] for e in available], [e['total_predictions'] for e in available]
        )
        if accuracy is not None:
            result[f'{metric}_accuracy'] = accuracy
            result[f'{metric}_accuracy_se'] = std_err
    for metric, (numerator, denominator) in CONDITIONAL_METRICS.items():
        available = [e for e in episodes if e[numerator] is not None and e[denominator] is not None]
        if not available:
            continue
        accuracy, std_err = ratio_and_se([e[numerator] for e in available], [e[denominator] for e in available])
        if accuracy is not None:
            result[f'{metric}_count'] = sum(e[numerator] for e in available)
            result[f'{metric}_accuracy'] = accuracy
            result[f'{metric}_accuracy_se'] = std_err
    return result


def process_logs(experiment_folder: str) -> None:
    """
    Read and compare planner logs from experiment folder.
    
    Args:
        experiment_folder: Path to the experiment folder (relative or absolute)
    """
    experiment_path = Path(experiment_folder)
    logs_dir = experiment_path / "results" / "val.json.gz" / "planner-last-step-log"
    
    if not logs_dir.exists():
        print(f"Error: Logs directory not found at: {logs_dir}")
        sys.exit(1)
    
    log_files = sorted(logs_dir.glob("planner-last-step-log-*.json"))
    
    if not log_files:
        print(f"Warning: No log files found in {logs_dir}")
        return
    
    print(f"Processing {len(log_files)} log file(s)...\n")
    
    invalid_count = 0
    
    # agent_id -> phase -> counts per episode
    episodes = {agent_id: {phase: [] for phase in PHASES} for agent_id in ['0', '1']}
    
    for log_file in log_files[:]:
        try:
            with open(log_file, 'r') as f:
                log_data = json.load(f)
            
            if 'oaa_preds_and_labels' not in log_data:
                invalid_count += 1
                continue
            
            print(f"{'='*70}")
            print(f"File: {log_file.name}")
            print(f"{'='*70}")
            
            for agent_id in ['0', '1']:
                comparison = compare_predictions_for_agent(log_data, agent_id)
                if not comparison:
                    continue
                for phase in PHASES:
                    episodes[agent_id][phase].append(count_matches(comparison, phase))
                
                counts = episodes[agent_id]["all"][-1]
                print(f"\nAgent {agent_id}:")
                print(f"Total Predictions: {counts['total_predictions']}")
                if counts['total_predictions'] > 0:
                    for metric, description in METRICS.items():
                        print(f"{description}: {counts[metric]} ({counts[metric]/counts['total_predictions']:.2%})")

            print()
        
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON in {log_file.name}: {e}")
        except Exception as e:
            print(f"Error: Failed to process {log_file.name}: {e}")

    results = {
        agent_id: {phase: summarize(episodes[agent_id][phase]) for phase in PHASES}
        for agent_id in ['0', '1']
    }

    print(f"\n{'='*70}")
    print("Summary of Results (accuracy, standard error clustered by episode):")
    for agent_id in ['0', '1']:
        for phase in PHASES:
            agent_results = results[agent_id][phase]
            total_predictions = agent_results['total_predictions']
            if total_predictions == 0:
                continue
            print(f"\nAgent {agent_id}, {phase.replace('_', ' ')}:")
            print(f"Total Predictions: {total_predictions} (in {agent_results['episodes_with_predictions']} episodes)")
            for metric in ALL_METRICS:
                if f'{metric}_accuracy' not in agent_results:
                    continue
                description = METRICS.get(metric) or f"{METRICS[metric[len('strict_'):]]}, strict"
                std_err = agent_results[f'{metric}_accuracy_se']
                print(f"{description}: {agent_results[f'{metric}_count']} ({agent_results[f'{metric}_accuracy']:.2%}"
                      f", SE {'-' if std_err is None else f'{std_err:.2%}'})")
    print(f"\nFinished processing logs. Invalid log files: {invalid_count}/{len(log_files)}")
    
    # Save results to JSON file
    output_path = experiment_path / "results" / "oana_pred_eval.json"
    output_data = {
        'total_log_files': len(log_files),
        'invalid_log_files': invalid_count,
        'valid_log_files': len(log_files) - invalid_count,
        'results': {agent_id: results[agent_id]["all"] for agent_id in ['0', '1']},
        'results_before_partner_done': {agent_id: results[agent_id]["before_partner_done"] for agent_id in ['0', '1']},
        'results_after_partner_done': {agent_id: results[agent_id]["after_partner_done"] for agent_id in ['0', '1']},
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"Results saved to: {output_path}")
    
    # Save results to CSV file
    csv_output_path = experiment_path / "results" / "oana_pred_eval.csv"
    with open(csv_output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        headers = ['metric', 'agent_0_count', 'agent_0_accuracy', 'agent_1_count', 'agent_1_accuracy',
                   'agent_0_accuracy_se', 'agent_1_accuracy_se']
        writer.writerow(headers)
        
        # Write metrics rows
        for phase in PHASES:
            suffix = '' if phase == 'all' else f'_{phase}'
            agent_0, agent_1 = results['0'][phase], results['1'][phase]
            writer.writerow([f'total_predictions{suffix}', agent_0['total_predictions'], '', agent_1['total_predictions'], '', '', ''])
            for metric in [*ALL_METRICS, *CONDITIONAL_METRICS]:
                if f'{metric}_count' not in agent_0 and f'{metric}_count' not in agent_1:
                    continue
                writer.writerow([
                    f'{metric}{suffix}',
                    agent_0.get(f'{metric}_count', 0), agent_0.get(f'{metric}_accuracy', ''),
                    agent_1.get(f'{metric}_count', 0), agent_1.get(f'{metric}_accuracy', ''),
                    agent_0.get(f'{metric}_accuracy_se', ''), agent_1.get(f'{metric}_accuracy_se', ''),
                ])
    
    print(f"Results saved to: {csv_output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python oana_pred_eval.py <relative_path_to_experiment_folder>")
        sys.exit(1)
    
    experiment_folder = sys.argv[1]
    process_logs(experiment_folder)
