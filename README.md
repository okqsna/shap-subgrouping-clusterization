# Unstable SHAP: Identifying At-Risk Data Points

> Experiments exploring input-feature profiles associated with unstable SHAP explanations as part of RAI for Ukraine research.

## Repository structure

- `notebooks/` contains the experiment notebooks.
- `scripts/` contains helper functions for data loading, instability metrics, subgroup discovery, and validation.

## Installation

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data source

The saved explanations and reference code come from [SHAP Multiplicity](https://github.com/Aguno/SHAP_Multiplicity).

