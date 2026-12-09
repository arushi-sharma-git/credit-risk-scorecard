# End-to-End Credit Risk Scorecard & Challenger (Lending Club)

A production-style credit risk modeling, validation, monitoring, and serving system built on **2.26M Lending Club loans (2007–2018 Q4)**. It combines a classical, regulatory-style **Weight-of-Evidence (WoE) Logistic Regression Scorecard** with points scaling (`base = 600`, `50:1` odds, `PDO = 20`) and a **Monotonic-Constrained LightGBM Challenger**, backed by out-of-time validation, isotonic calibration, adverse action reason codes, PSI drift monitoring, proxy fairness checks, a FastAPI scoring service, a React + Recharts dashboard, and Docker packaging.

---

## Architecture

```mermaid
flowchart LR
    Raw["Raw CSV (2.26M rows)<br/>accepted_2007_to_2018Q4.csv"] --> Audit["Streaming Audit & Target<br/>audit.py / target.py"]
    Raw --> Load["Chunked Load & Parquet Cache<br/>load.py"]
    Load --> Split["Out-of-Time Split<br/>2012-14 Train | 2015 Valid | 2016 Test"]
    Split --> Clean["Train-Only Cleaner<br/>clean.py -> cleaning_params.json"]
    Clean --> Bin["Custom WoE Binner & IV/VIF Select<br/>binning.py / selection.py"]
    Bin --> Scorecard["WoE Logistic Scorecard & Points<br/>scorecard.py / scaling.py"]
    Clean --> Challenger["Monotonic LightGBM Challenger<br/>challenger.py"]
    Scorecard --> Eval["Calibration, Strategy, PSI, Fairness, Reason Codes"]
    Challenger --> Eval
    Eval --> Artifacts["artifacts/ (JSON, TXT, PKL)"]
    Artifacts --> API["FastAPI Service (api/main.py)<br/>Reuses src/scorecard/"]
    API --> Dashboard["React + Vite + Recharts UI<br/>dashboard/"]
```

**Core engineering invariant:** Training writes all serialized parameters and precomputed reports into `artifacts/`. `api/service.py` imports `Cleaner`, `WoEBinner`, `ScorecardModel`, `ChallengerModel`, and `reason_codes` directly from `src/scorecard/`—eliminating train/serve preprocessing skew.

---

## Dataset Setup

1. Download the public Kaggle **Lending Club** dataset (`wordsforthewise/lending-club`, `accepted_2007_to_2018Q4.csv`, ~1.67 GB).
2. Place the file at:
   ```text
   data/raw/accepted_2007_to_2018Q4.csv
   ```
   *(You may also use `.csv.gz` and update `paths.raw_data` in `config.yaml`.)*

---

## How to Run

### 1. Local Environment Setup
```bash
make setup        # creates .venv, installs requirements.txt and editable package
```

### 2. Audit, Train, Test, and Lint
```bash
make audit        # runs streaming CSV audit -> docs/data_audit.md & artifacts/reports/data_audit.json
make train        # runs end-to-end pipeline -> artifacts/ & artifacts/reports/
make test         # runs 24 unit, integration, leakage-guard, and API train/serve parity tests
make lint         # runs ruff and black --check across src, api, and tests
```

### 3. Run API & Dashboard Locally
In terminal 1:
```bash
make api          # FastAPI on http://localhost:8000 (Swagger docs at /docs)
```
In terminal 2:
```bash
cd dashboard && npm install
make dashboard    # Vite dev server on http://localhost:5173 (or preview on 3000)
```

### 4. Run with Docker Compose
After running `make train` locally (so `artifacts/` is populated and mounted read-only):
```bash
make up           # docker compose up --build (API :8000, Dashboard :3000)
make down         # stop containers
```

### 5. Deploy to Cloud (Vercel Dashboard + Render API)
Because the Python ML stack (`scipy`, `pandas`, `sklearn`, `lightgbm`, `shap`) exceeds Vercel's 250 MB serverless function limit, deploy as a split stack:
1. **Backend (Render):** Connect this repo on Render using [render.yaml](render.yaml) (Docker runtime using [api/Dockerfile](api/Dockerfile), preconfigured with `CORS_ORIGIN_REGEX=https://.*\.vercel\.app`).
2. **Frontend (Vercel):** Import this repo on Vercel with **Root Directory** set to `dashboard` (uses [dashboard/vercel.json](dashboard/vercel.json)) and add environment variable `VITE_API_URL=https://<your-render-api-url>`.

---

## Real Empirical Results (Out-of-Time Test: 2016)

- **Population:** `2,260,701` raw loans → `1,348,099` resolved (`19.98%` bad rate) → `821,849` resolved 36-month loans across `2012–2016`:
  - **Train (2012–2014):** `306,462` loans (`13.25%` bad rate)
  - **Validation (2015):** `283,026` loans (`14.89%` bad rate)
  - **Out-of-Time Test (2016):** `232,361` loans (`19.85%` bad rate)

### Model Performance & Ablations

| Model / Variant | Split | AUC | Gini | KS | Brier | Log Loss |
|---|---|---:|---:|---:|---:|---:|
| **WoE Scorecard (9 features, no grade/FICO)** | Train | 0.6326 | 0.2653 | 0.1925 | 0.1120 | 0.3784 |
| **WoE Scorecard (9 features, no grade/FICO)** | Valid | 0.6284 | 0.2567 | 0.1850 | 0.1240 | 0.4099 |
| **WoE Scorecard (9 features, no grade/FICO)** | **Test** | **0.6388** | **0.2776** | **0.2012** | **0.1593** | **0.5018** |
| **LightGBM Challenger (Monotonic, 25 features)** | Train | 0.6860 | 0.3720 | 0.2689 | 0.1089 | 0.3656 |
| **LightGBM Challenger (Monotonic, 25 features)** | Valid | 0.6657 | 0.3314 | 0.2379 | 0.1215 | 0.4001 |
| **LightGBM Challenger (Monotonic, 25 features)** | **Test** | **0.6748** | **0.3497** | **0.2513** | **0.1550** | **0.4866** |
| LightGBM (Unconstrained comparison) | Test | 0.6916 | 0.3832 | 0.2782 | 0.1535 | 0.4818 |
| Ablation: Scorecard + Bureau FICO (`fico_avg`) | Test | 0.6590 | 0.3179 | 0.2266 | 0.1567 | 0.4920 |
| Ablation: Scorecard + LC Grade (`sub_grade`, `int_rate`) | Test | 0.6847 | 0.3695 | 0.2687 | 0.1539 | 0.4819 |

### Cutoff Strategy, Calibration, Stability & Fairness Highlights
- **Cutoff Strategy (70% approval, score ≥ 538.7):** Reduces approved test bad rate from `19.85%` to `15.73%`, avoiding `20,538` defaults (`44.5%` of all test bads). Top vs. bottom score deciles separate risk by `4.3×` (`8.08%` vs. `34.84%` bad rate).
- **Calibration:** Isotonic regression fit on 2015 validation improves 2016 test Brier score (`0.1593 → 0.1562` for scorecard; `0.1550 → 0.1525` for challenger), while a positive test calibration intercept (`0.523`) reflects the genuine `+4.96pp` vintage default-rate shift from 2015 to 2016.
- **Population Stability (PSI):** Score PSI vs. train is `0.0108` (valid) and `0.0237` (test)—well below the `0.10` warning threshold. Only `mort_acc` (`0.1096` valid, `0.1221` test) enters the warning band due to its mid-2012 coverage rollout.
- **Fairness (Illustrative Proxies):** Lending Club public data lacks protected demographic attributes. Across `addr_state`, no state falls below the `0.80` adverse impact ratio (min `0.915` in FL). Income (`<$40k` AIR `0.334`) and credit-history (`<7 yrs` AIR `0.550`) show expected risk-driven approval differentials.

### Visual Evaluation (Generated from `artifacts/reports/`)

![ROC and KS Curves](docs/images/model_performance.png)

![Test Score Distribution and Calibration](docs/images/score_and_calibration.png)

### Interactive Dashboard (`dashboard/`)
The React + Recharts UI consumes `/reports/*` and `/score` from FastAPI across 8 tabs with light/dark mode support:
1. **Overview & Distribution:** Test KPI cards, split/ablation table, and good-vs-bad score histogram.
2. **ROC & KS Comparison:** Overlaid ROC curves and KS curve with max KS marker.
3. **Calibration:** Reliability plot before vs. after isotonic calibration.
4. **Stability (PSI):** Feature and score PSI drift table color-coded by status.
5. **Scorecard Table:** Searchable, collapsible per-variable WoE bins and points table.
6. **Strategy & Cutoffs:** Approval-rate cutoffs and decile score-band breakdown.
7. **Fairness Check:** Proxy group approval, bad rate, and 80%-rule adverse impact table with explicit limitation banner.
8. **Score an Applicant:** Live form posting to `POST /score` (Scorecard or Challenger) returning score, PD, risk band, and top 4 adverse reason codes.

---

## Repository Structure

```text
credit-scorecard/
├── config.yaml                  # All paths, split years, binning, scaling, monotone constraints
├── Makefile                     # setup, audit, train, test, lint, api, dashboard, up, down
├── docker-compose.yml           # Multi-container API + Nginx dashboard stack
├── pyproject.toml               # Build, pytest, ruff, and black configuration
├── requirements.txt             # Python dependencies
├── api/
│   ├── main.py                  # FastAPI endpoints (/health, /model-info, /score, /score/batch, /reports/{name})
│   ├── schemas.py               # Pydantic v2 validation schemas
│   ├── service.py               # Artifact loader & inference service (reuses src/scorecard/)
│   ├── Dockerfile
│   └── tests/test_api.py        # Endpoint + 20-row train/serve parity tests
├── dashboard/                   # React 18 + Vite + Recharts SPA + Dockerfile + nginx.conf
├── docs/
│   ├── architecture.md
│   ├── data_audit.md            # Generated streaming audit report
│   ├── model_development_document.md
│   ├── interview_notes.md       # One-page technical study sheet
│   └── images/                  # Generated evaluation plots
├── notebooks/
│   ├── 01_data_audit.ipynb
│   └── 02_binning_exploration.ipynb
├── src/scorecard/
│   ├── config.py
│   ├── pipeline.py              # End-to-end training & reporting entrypoint
│   ├── data/                    # load.py, audit.py, clean.py, target.py, split.py
│   ├── features/                # binning.py (custom WoEBinner), engineering.py, selection.py
│   ├── models/                  # scorecard.py, scaling.py, challenger.py, calibration.py
│   ├── evaluation/              # metrics.py, report.py, strategy.py
│   ├── explain/                 # reason_codes.py (points lost + SHAP)
│   └── monitoring/              # psi.py, fairness.py
└── tests/                       # Unit tests for binning, cleaning/leakage, scaling, metrics, PSI, split, reason codes
```

---

## Key Design Decisions

1. **Zero Data Leakage:** All stateful preprocessing (winsorization caps, rare-category merges, WoE bins, IV/correlation/VIF filters) fits strictly on `2012–2014` train; early stopping, LightGBM tuning, and isotonic calibration fit on `2015` validation; `2016` test is touched once.
2. **Honest Baseline Isolation:** Lending Club's `grade`/`sub_grade`/`int_rate` and bureau `fico_range_*` are excluded by default so the scorecard relies on borrower fundamentals rather than circular third-party scores, with ablations quantifying their incremental lift.
3. **Custom Interpretable `WoEBinner`:** Implemented from scratch with quantile pre-binning, minimum 5% bin size, dedicated missing-value bin, `0.5` Laplace smoothing, and monotonic WoE merging (`WoE = ln(%good / %bad)`).
4. **Maturity-Bias Control:** Filtered to 36-month loans through 2016 so outcomes are resolved prior to the 2018 Q4 dataset cutoff.

---

## Limitations & Suggested Next Steps

- **Limitations:** No reject inference on declined applications; historical 2012–2016 Lending Club cohort may not reflect current macro regimes or prime bank portfolios; fairness checks rely on imperfect application proxies due to absent demographic fields.
- **Next Steps:**
  1. Add rolling out-of-time backtesting across multiple vintages and periodic PD recalibration triggers.
  2. Implement reject inference (e.g., parceling or fuzzy augmentation) if declined-applicant data is introduced.
  3. Add score-band pricing / credit-limit optimization in the strategy simulator.
  4. See [`docs/model_development_document.md`](docs/model_development_document.md) and [`docs/interview_notes.md`](docs/interview_notes.md) for full details.
