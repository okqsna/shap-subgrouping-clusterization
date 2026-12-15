
from importlib import util
from itertools import combinations
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from .data_processing import DATASET_INFO, RUN_IDS, download_once, load_saved_runs, sha256_file
from .metrics import TOP_K, compute_baseline_table, distance_between_runs, published_row

COMMIT = "cc6ca11550d99570460d88bba77bd9990c898535"
GITHUB_RAW = f"https://raw.githubusercontent.com/Aguno/SHAP_Multiplicity/{COMMIT}"
DATA_URL = "https://osf.io/download/6abea775de589d9ef0d0e973/"
ARCHIVE_SHA256 = "a1ce8b518e08946f7b90b52b10dd5716eed2b459c259d1f72044cc70a383f210"
METRICS = ("l2", "jaccard", "rbo")


def input_path(root, filename, explicit_path=None, extra_candidates=()):
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(f"Explicit input file does not exist: {path}")
        return path
    directories = (root / "data" / "raw", root / "data", root / "rai_shap_cache")
    candidates = (*extra_candidates, *(folder / filename for folder in directories))
    return next((path for path in candidates if path.is_file()), directories[0] / filename)


def ensure_input(path, url, download_missing):
    if path.is_file():
        return path
    if not download_missing:
        raise FileNotFoundError(f"Missing input: {path}. Supply the file or set download_missing=True.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return download_once(url, path)


def reproduce(project_root=None, dataset="gmsc", model="ftt",
              method="random", *, archive_file=None, counts_file=None, baseline_file=None,
              download_missing=True, strict=False, verbose=True):
    """Return reproduction results and the input table for hypothesis analysis.

    All metrics are computed for the same five saved background runs.
    The original baseline grids, Top-3 setting, strict `>` comparisons, and
    minimum-baseline threshold are retained through the existing helpers.

    Results include shap_runs, query_data, feature_names, run_pairs,
    distances, baseline_tables, thresholds, point_summaries, paper_comparison,
    analysis_data, settings, and paths. No subgroup search is performed.
    """
    if dataset not in DATASET_INFO:
        raise ValueError(f"Choose dataset from {tuple(DATASET_INFO)}")
    if model not in ("dt", "rf", "xgb", "mlp", "ftt"):
        raise ValueError("Choose model: dt, rf, xgb, mlp, or ftt.")
    if method not in ("random", "kmeans", "pred_stratified", "cte"):
        raise ValueError("Choose method: random, kmeans, pred_stratified, or cte.")
    if TOP_K != 3:
        raise ValueError("Paper reproduction requires TOP_K=3 in scripts/metrics.py.")

    root = (Path(project_root).expanduser().resolve() if project_root is not None
            else Path(__file__).resolve().parents[1])
    if not root.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {root}")

    archive_path = input_path(root, "shap-multiplicity-data-all.zip", archive_file)
    baseline_path = input_path(root, f"baseline_{COMMIT}.py", baseline_file,
                               extra_candidates=(root / "scripts" / "vendor" / "paper_baseline.py",))
    counts_path = input_path(root, f"paper_counts_{COMMIT}.csv", counts_file)
    archive_path = ensure_input(archive_path, DATA_URL, download_missing)
    if sha256_file(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Archive checksum differs from the original release.")
    baseline_path = ensure_input(baseline_path, GITHUB_RAW + "/baseline.py", download_missing)
    counts_path = ensure_input(counts_path,
        GITHUB_RAW + "/figures_b/background_table/pair_exceedance_counts.csv", download_missing)

    spec = util.spec_from_file_location("paper_baseline", baseline_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load baseline source: {baseline_path}")
    paper_baseline = util.module_from_spec(spec)
    sys.modules[spec.name] = paper_baseline
    spec.loader.exec_module(paper_baseline)
    paper_counts = pd.read_csv(counts_path)

    shap_runs, query_data, feature_names = load_saved_runs(archive_path, dataset, model, method)
    query_data.index.name = "data_index"
    n_runs, n_queries, n_features = shap_runs.shape
    run_pairs = list(combinations(range(n_runs), 2))
    pair_names = [f"s{RUN_IDS[a]}_vs_s{RUN_IDS[b]}" for a, b in run_pairs]
    distances, baseline_tables, thresholds, point_summaries = {}, {}, {}, {}
    analysis_data = query_data[feature_names].copy()
    comparison_rows = []

    for metric in METRICS:
        matrix = np.column_stack([
            distance_between_runs(paper_baseline, shap_runs[a], shap_runs[b], metric)
            for a, b in run_pairs
        ])
        if matrix.shape != (n_queries, len(run_pairs)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid distance matrix for {metric}: {matrix.shape}")
        table = compute_baseline_table(paper_baseline, metric, n_features).copy()
        cutoff = float(table["baseline_distance"].min())
        above = matrix > cutoff
        means = matrix.mean(axis=1)
        summary = pd.DataFrame({
            "mean_distance": means,
            "pairs_above_baseline": above.sum(axis=1),
            "pair_percent_above": 100 * above.mean(axis=1),
            "mean_above_baseline": means > cutoff,
        }, index=query_data.index)
        expected = published_row(paper_counts, dataset, model, method, metric)
        exceed_count = int(above.sum())
        matches = (
            exceed_count == int(expected["n_exceed"])
            and matrix.size == int(expected["n_observations"])
            and np.isclose(cutoff, expected["threshold"], rtol=0, atol=1e-12)
        )


        comparison_rows.append({
            "distance": metric,
            "computed_baseline": cutoff,
            "published_baseline": float(expected["threshold"]),
            "pairs_above": exceed_count,
            "published_pairs_above": int(expected["n_exceed"]),
            "comparisons": matrix.size,
            "published_comparisons": int(expected["n_observations"]),
            "recomputed_paper_percent": 100 * exceed_count / matrix.size,
            "published_paper_percent": float(expected["percent"]),
            "points_mean_above_percent": 100 * (means > cutoff).mean(),
            "matches_paper": bool(matches),
        })


        distances[metric] = matrix
        baseline_tables[metric] = table
        thresholds[metric] = cutoff
        point_summaries[metric] = summary
        if metric in ("jaccard", "rbo"):
            analysis_data[f"mean_{metric}"] = means

    paper_comparison = pd.DataFrame(comparison_rows).set_index("distance")
    mismatched = paper_comparison.index[~paper_comparison["matches_paper"]].tolist()
    if mismatched:
        message = f"Paper reproduction differs for: {', '.join(mismatched)}. Check paper_comparison."
        if strict:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
    if verbose:
        print(f"{dataset} / {model} / {method}: {n_runs} runs, {n_queries:,} points, "
              f"{n_features} features, {len(run_pairs)} pairs per point.")
        print("All metrics match paper:", not mismatched)

    return {
        "shap_runs": shap_runs,
        "query_data": query_data,
        "feature_names": feature_names,
        "run_pairs": run_pairs,
        "pair_names": pair_names,
        "distances": distances,
        "baseline_tables": baseline_tables,
        "thresholds": thresholds,
        "point_summaries": point_summaries,
        "paper_comparison": paper_comparison,
        "analysis_data": analysis_data,
        "settings": {"dataset": dataset, "model": model, "method": method,
                     "commit": COMMIT, "top_k": TOP_K, "rbo_p": 1 - 1 / n_features,
                     "numpy_version": np.__version__, "pandas_version": pd.__version__},
        "paths": {"project_root": root, "archive": archive_path,
                  "baseline": baseline_path, "paper_counts": counts_path}
    }
