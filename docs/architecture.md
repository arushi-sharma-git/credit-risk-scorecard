# System Architecture

## Overview
The credit risk scorecard follows a strict offline-training / artifact-driven serving separation:

```mermaid
flowchart LR
    Raw["Raw CSV<br/>accepted_2007_to_2018Q4.csv"] --> Audit["Audit & Target<br/>audit.py / target.py"]
    Raw --> Load["Chunked Load & Parquet Cache<br/>load.py"]
    Load --> Split["Out-of-Time Split<br/>2012-14 / 2015 / 2016"]
    Split --> Clean["Train-Only Cleaner<br/>clean.py"]
    Clean --> Bin["WoE Binner & IV/VIF Select<br/>binning.py / selection.py"]
    Bin --> Scorecard["WoE Logistic Scorecard & Scaling<br/>scorecard.py / scaling.py"]
    Clean --> Challenger["Monotonic LightGBM Challenger<br/>challenger.py"]
    Scorecard --> Eval["Calibration, Metrics, Strategy<br/>PSI, Fairness, Reason Codes"]
    Challenger --> Eval
    Eval --> Artifacts["artifacts/<br/>JSON, TXT, PKL"]
    Artifacts --> API["FastAPI Service<br/>api/main.py"]
    API --> Dashboard["React + Recharts UI<br/>dashboard/"]
```

## Key Invariants
1. **Zero Data Leakage:** Winsorization percentiles, rare-category thresholds, WoE bins, VIF/correlation filters, and probability calibrators are fit strictly on their designated splits (`train` for preprocessing/binning/models, `valid` for early stopping/tuning/calibration, `test` touched once for final reporting).
2. **Train/Serve Parity:** `api/service.py` imports `Cleaner`, `WoEBinner`, `ScorecardModel`, `ChallengerModel`, and `reason_codes` directly from `src/scorecard/` using serialized parameters from `artifacts/`. No preprocessing logic is duplicated in the API.
3. **Artifact Isolation:** Docker containers mount `artifacts/` read-only; training is executed offline via `make train`.
