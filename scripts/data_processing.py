from pathlib import Path
import hashlib
import pickle
import urllib.request
import zipfile

import numpy as np
import pandas as pd


DATASET_INFO = {
    "german":   {"n_queries": 198,  "n_features": 16, "n_chunks": 1},
    "diabetes": {"n_queries": 79,   "n_features": 8,  "n_chunks": 1},
    "acs":      {"n_queries": 9192, "n_features": 8,  "n_chunks": 100},
    "gmsc":     {"n_queries": 9000, "n_features": 10, "n_chunks": 100},
}
RUN_IDS = tuple(range(5))

def download_once(url, destination):
    destination = Path(destination)
    if destination.is_file():
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {destination.name} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "RAI-SHAP-Lesson/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        downloaded, last_report = 0, 0
        while block := response.read(8 * 1024 * 1024):
            output.write(block)
            downloaded += len(block)
            if downloaded - last_report >= 100 * 1024 * 1024:
                print(f"  {downloaded / 1024**2:.0f} MiB received")
                last_report = downloaded
    temporary.replace(destination)
    return destination

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_saved_runs(archive, dataset, model, method):
    info = DATASET_INFO[dataset]
    runs, reference_data, reference_features = [], None, None
    with zipfile.ZipFile(archive) as saved:
        for run_id in RUN_IDS:
            stem = f"results_tree/{dataset}_{model}_0_0_{method}_s{run_id}"
            names = ([stem + "_sv.pkl"] if info["n_chunks"] == 1 else
                     [stem + f"_c{chunk}_sv.pkl" for chunk in range(info["n_chunks"])])
            values, data = [], []
            for name in names:
                # A missing chunk raises an error; it is never silently skipped.
                with saved.open(name) as source:
                    explanation = pickle.load(source)
                feature_names = list(explanation.feature_names)
                if reference_features is None:
                    reference_features = feature_names
                if feature_names != reference_features:
                    raise ValueError(f"Feature order differs in {name}")
                values.append(np.asarray(explanation.values))
                data.append(pd.DataFrame(explanation.data, columns=feature_names))

            run_values = np.concatenate(values, axis=0)
            run_data = pd.concat(data, ignore_index=True)
            expected_shape = (info["n_queries"], info["n_features"])
            if run_values.shape != expected_shape or not np.isfinite(run_values).all():
                raise ValueError(f"Incomplete or invalid explanation array for run index {run_id}")
            if reference_data is None:
                reference_data = run_data
            elif not run_data.equals(reference_data):
                raise ValueError(f"The saved query rows differ for run index {run_id}")
            runs.append(run_values)
    return np.stack(runs), reference_data, reference_features