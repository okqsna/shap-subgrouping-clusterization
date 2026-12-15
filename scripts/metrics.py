from functools import lru_cache
import pandas as pd

TOP_K = 3

def published_row(paper_counts, dataset, model, method, metric):
    metric_key = {"l2": "l2", "jaccard": "jac", "rbo": "rbo"}[metric]
    selected = paper_counts[
        (paper_counts["dataset"] == dataset)
        & (paper_counts["model"] == model)
        & (paper_counts["method"] == method)
        & (paper_counts["explainer"] == "kernel_shap")
        & (paper_counts["metric"] == metric_key)
    ]
    if len(selected) != 1:
        raise ValueError("The selected setting has no unique paper reference row.")
    return selected.iloc[0]

def distance_between_runs(paper_baseline, first, second, metric):
    d = first.shape[1]
    if metric == "l2":
        return paper_baseline.compute_l2_distance(first, second)
    if metric == "jaccard":
        return paper_baseline.compute_jaccard_distance(first, second, r=TOP_K)
    if metric == "rbo":
        return paper_baseline.compute_rbo_distance(first, second, r=d, p=1 - 1 / d)
    raise ValueError("Unknown distance.")

@lru_cache(maxsize=None)
def compute_baseline_table(paper_baseline, metric, d):
    rows = []
    if metric == "l2":
        r = max(1, d // 3)
        for rho in [0.6, 0.7, 0.8]:
            for kappa in range(5, 16):
                value = paper_baseline.compute_l2_baseline(d=d, r=r, rho=rho, kappa=kappa, T=0.4)
                rows.append({"rho": rho, "kappa": kappa, "baseline_distance": value})
    else:
        for q in [0.3, 0.4, 0.5]:
            if metric == "jaccard":
                result = paper_baseline.compute_jaccard_baseline(
                    d=d, r=TOP_K, q=q, n_trials=20000, seed=0, return_std=False
                )
            elif metric == "rbo":
                result = paper_baseline.compute_rbo_baseline_simplified(
                    d=d, r=d, p=1 - 1 / d, q=q, n_trials=20000, seed=0
                )
            else:
                raise ValueError("Unknown distance.")
            rows.append({"q": q, "baseline_distance": result["mean"]})
    return pd.DataFrame(rows)