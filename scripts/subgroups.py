from collections import Counter
import numpy as np
import pandas as pd
import pysubgroup as sd

def discover_subgroups(discovery_data, feature_names,
                       metrics=["jaccard", "rbo"], *, n_bins=6,
                       result_set_size=5, depth=3, min_size=100,
                       a=0.5, beam_width=50):
    """
    Discovering subgroups with elevated mean SHAP explanation instability metrics (Top-3 Jaccard and RBO)
    with DFS, Apriori and Beam Search separately for each requested metric, using the same candidate conditions and search settings. 
    Each subgroup rule is a combination of feature conditions.

    :param discovery_data: DataFrame with records for discovery and mean SHAP explanation instability metrics.
    :param feature_names: List of feature names to consider for subgroup discovery.
    :param metrics: List of metrics to optimize for subgroup discovery
    :param n_bins: Number of bins to use for discretizing numeric features.
    :param result_set_size: Number of top subgroups to return for each metric and algorithm
    :param depth: Maximum number of conditions in a subgroup rule.
    :param min_size: Minimum number of records in a subgroup.
    :param a: Parameter for StandardQFNumeric quality function.
    :param beam_width: Beam width for Beam Search algorithm.
    """
    feature_names, metrics = list(feature_names), tuple(metrics)

    search_space = sd.generate_conditions(discovery_data[feature_names], n_bins=n_bins, numeric_candidates="thresholds")
    all_algorithms = {"DFS":  sd.DFS(), 
                      "Apriori": sd.Apriori(), 
                      "Beam Search": sd.BeamSearch(beam_width=beam_width)}
    results, tables = {}, {}

    for algorithm_name, algorithm in all_algorithms.items():
        results[algorithm_name], tables[algorithm_name] = {}, {}

        for metric in metrics:
            target = sd.NumericTarget().fit(discovery_data, f"mean_{metric}")
            task = sd.SubgroupDiscoveryTask(data=discovery_data, target=target, search_space=search_space,
                                            qf=sd.StandardQFNumeric(a=a), result_set_size=result_set_size,
                                            depth=depth, filters=[sd.MinSizeFilter(min_size)])

            result = algorithm.execute(task)
            results[algorithm_name][metric] = result
            tables[algorithm_name][metric] = sd.to_dataframe(result, discovery_data, target)

    return {"results": results, "tables": tables}

def same_rule(results):
    """
    Helper function to count how many times the same rule appears in a list of results. 

    :param results: List of (quality, rule) tuples.
    """
    return Counter(tuple(sorted(str(condition) for condition in rule.conditions)) for _, rule in results)

def group_data(results, data):
    """
    Helper function to count if the same group of records is selected by the same rule in a list of results.

    :param results: List of (quality, rule) tuples.
    :param data: Validation data.
    """
    return Counter(tuple(sorted(sd.subgroup_data(rule, data).index)) for _, rule in results)

def compare_algorithms(all_results, data, reference_algorithm="DFS"):
    """
    Compare the results of different subgroup discovery algorithms for the same metric and data.
    """
    reference_results = all_results[reference_algorithm]

    for name, metric_results in all_results.items():
        if name == reference_algorithm:
            continue

        if metric_results.keys() != reference_results.keys():
            return False

        for metric, reference in reference_results.items():
            current = metric_results[metric]

            if (len(reference) != len(current)) or (same_rule(reference) != same_rule(current)) or (group_data(reference, data) != group_data(current, data)):
                return False

            if not np.allclose(sorted(float(q) for q, _ in reference), sorted(float(q) for q, _ in current), rtol=1e-9, atol=1e-12):
                return False

    return True

def validate_subgroups(subgroup_results, validation_data, thresholds, metrics=("jaccard", "rbo")):
    """
    Checking the subgroups on validation data and calculating the mean, min, max, difference, 
    and number of records above the threshold for each metric.

    :param subgroup_results: Dictionary of subgroup discovery results for each metric.
    :param validation_data: DataFrame with records for validation and mean SHAP explanation instability metrics
    :param thresholds: Dictionary of thresholds for each metric.
    :param metrics: Metrics to validate.
    """
    rows = []

    for search_metric, rules in subgroup_results.items():
        for _, rule in rules:
            group = sd.subgroup_data(rule, validation_data)
            rest = validation_data.drop(index=group.index)

            row = {"search_metric": search_metric, "rule": str(rule),
                   "n_points": len(group), "n_rest": len(rest),
                   "coverage": len(group) / len(validation_data)
            }

            for metric in metrics:
                column = f"mean_{metric}"
                values = group[column]
                group_mean = values.mean()
                above = values > thresholds[metric]

                row.update({f"{metric}_mean": group_mean, f"{metric}_min": values.min(),
                            f"{metric}_max": values.max(), f"{metric}_difference": group_mean - rest[column].mean(),
                            f"{metric}_above": int(above.sum()), f"{metric}_percent_above": 100 * above.mean()})

            rows.append(row)

    columns = ["search_metric", "rule", "n_points", "n_rest", "coverage"]
    columns += [c for metric in metrics for c in (f"{metric}_min", f"{metric}_max", f"{metric}_mean", f"{metric}_difference",
                                                  f"{metric}_above", f"{metric}_percent_above")]
    return pd.DataFrame(rows, columns=columns)


def subgroup_overlap(first_rules, second_rules, data, first_prefix="J", 
                     second_prefix="R", *, thresholds=None, first_metric="jaccard", second_metric="rbo"):
    """
    Find the overlap between two sets of subgroups (for 2 metrics), 
    returning a DataFrame with the number of records in each intersection.
    
    :param first_rules: List of (quality, rule) tuples for the first metric.
    :param second_rules: List of (quality, rule) tuples for the second metric.
    :param data: DataFrame with records for validation and mean SHAP explanation instability metrics.
    :param first_prefix: Prefix for the first metric in the resulting DataFrame.
    :param second_prefix: Prefix for the second metric in the resulting DataFrame.
    :param thresholds: Optional dictionary of thresholds for each metric. If provided, only records exceeding the thresholds will be considered for overlap.
    :param first_metric: Name of the first metric to use for filtering records based on thresholds
    :param second_metric: Name of the second metric to use for filtering records based on thresholds
    """
    first_data = data
    second_data = data

    if thresholds:
        first_data = data.loc[data[f"mean_{first_metric}"] > thresholds[first_metric]]
        second_data = data.loc[data[f"mean_{second_metric}"] > thresholds[second_metric]]

    first_groups = [set(sd.subgroup_data(rule, first_data).index) for _, rule in first_rules]
    second_groups = [set(sd.subgroup_data(rule, second_data).index) for _, rule in second_rules]

    first_labels = [f"{first_prefix}{i + 1} ({len(group)})" for i, group in enumerate(first_groups)]
    second_labels = [f"{second_prefix}{i + 1} ({len(group)})" for i, group in enumerate(second_groups)]

    return pd.DataFrame([[len(first & second) for second in second_groups] for first in first_groups],
                        index=first_labels, columns=second_labels, dtype=int)
