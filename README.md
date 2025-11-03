# AI-Powered Digital Twin for Centrifugal Pump Health Monitoring & Fault Detection

This repository contains a small research/demo project that builds an AI-powered digital twin for centrifugal pump health monitoring and fault detection. It includes data preparation, model training, and a dashboard to visualize results and predictions.

Key features
- Prepare and augment sensor datasets for training
- Train ML models for fault detection / health classification
- Lightweight dashboard to inspect model predictions and run demos

Repository structure

- `check_cols.py` — utility to check dataset column consistency
- `validate.py` — validation utilities
- `requirements.txt` — Python dependencies
- `sensor.csv` — example sensor data (small/sample)
- `data/` — data preparation and synthetic data scripts
  - `prepare_augumented_dataset.py`
  - `pump_twin_data.csv`
  - `synthetic_data_generator.py`
  - `X_features.npy`, `y_labels.npy`, `y_pred_augmented.npy`, `y_test_augmented.npy`
- `models/` — feature preparation and training scripts
  - `prepare_features.py`
  - `train_model.py`
- `dashboard/` — small app to visualize results
  - `app.py`

Quick start

1) Create and activate a virtual environment (PowerShell)

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
pip install -r requirements.txt
```

3) Prepare data

- Inspect or place your raw sensor CSV in `data/` or use `sensor.csv` in the repo root as an example.
- Run the data preparation script to build training arrays (if provided):

```powershell
python data\prepare_augumented_dataset.py
```

4) Train the model

```powershell
python models\train_model.py
```

5) Run the dashboard

```powershell
python dashboard\app.py
```

Notes on files
- `models/prepare_features.py` — transforms raw signals into features used by the model.
- `data/synthetic_data_generator.py` — helper used to augment or synthesize training data.

Dataset and storage
- The repo includes small arrays (`.npy`) for quick experiments; keep larger raw datasets outside the repo or use a data storage solution. The current `.gitignore` already excludes large data files under `data/` and model artifacts under `models/`.

Recommended next steps
- (Optional) Add a `LICENSE` file — consider MIT for permissive reuse.
- Commit and push to your GitHub account (instructions below).
- Add unit tests and CI (GitHub Actions) for model training and dashboard lint checks.

How to add this project to GitHub

Option A — Create a repository on GitHub web UI
1. Create a new repository on GitHub (do not initialize with README/license if you want to push this repo's history).
2. From your project root in PowerShell run:

```powershell
git init
git add .
git commit -m "Initial commit: AI-powered digital twin for pump monitoring"
git remote add origin https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
git branch -M main
git push -u origin main
```

Replace `<YOUR_USERNAME>` and `<REPO_NAME>` with your GitHub username and desired repo name.

Option B — Using GitHub CLI (`gh`) (recommended if installed and authenticated)

```powershell
gh repo create <YOUR_USERNAME>/<REPO_NAME> --public --source=. --remote=origin --push
```

This will create the repo on GitHub, add `origin` remote and push your current code.

If you want, I can prepare a LICENSE and a minimal GitHub Actions workflow next.

Contact / credits
This README was generated to help document and ship the project. If you'd like a more detailed README (architecture diagrams, hyperparameters, sample outputs, or badges), tell me what to include and I will expand it.

---
_Generated: Nov 3, 2025_
