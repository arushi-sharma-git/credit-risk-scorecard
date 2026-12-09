"""Integration and train/serve parity tests for the FastAPI scoring API."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.service import ScorecardService
from scorecard.config import Settings
from scorecard.data.clean import Cleaner
from scorecard.features.binning import WoEBinner
from scorecard.models.challenger import ChallengerModel
from scorecard.models.scorecard import ScorecardModel

SAMPLE_APPLICANT = {
    "loan_amnt": 12000,
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "annual_inc": 65000,
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
    "dti": 18.5,
    "delinq_2yrs": 0,
    "earliest_cr_line": "2008-03",
    "inq_last_6mths": 1,
    "mths_since_last_delinq": None,
    "open_acc": 9,
    "pub_rec": 0,
    "revol_bal": 14500,
    "revol_util": 62.0,
    "total_acc": 21,
}


@pytest.fixture(scope="module")
def synthetic_artifacts(tmp_path_factory: pytest.TempPathFactory):
    """Create temporary trained artifacts if real artifacts are not yet present."""
    root = Path(__file__).resolve().parents[2]
    real_artifacts = root / "artifacts"
    if (real_artifacts / "scorecard.json").exists() and (
        real_artifacts / "challenger.txt"
    ).exists():
        return real_artifacts

    tmp_art = tmp_path_factory.mktemp("artifacts")
    cfg = Settings()
    df = pd.DataFrame(
        {
            "loan_amnt": [5000, 12000, 20000, 8000] * 30,
            "installment": [160, 400, 650, 260] * 30,
            "emp_length": ["10+ years", "5 years", "< 1 year", "2 years"] * 30,
            "home_ownership": ["MORTGAGE", "RENT", "RENT", "OWN"] * 30,
            "annual_inc": [95000, 65000, 35000, 55000] * 30,
            "verification_status": ["Not Verified", "Verified", "Source Verified", "Verified"] * 30,
            "purpose": ["credit_card", "debt_consolidation", "small_business", "home_improvement"]
            * 30,
            "addr_state": ["CA", "NY", "TX", "FL"] * 30,
            "dti": [8.5, 18.5, 32.0, 14.0] * 30,
            "delinq_2yrs": [0, 0, 2, 0] * 30,
            "earliest_cr_line": ["Jan-2000", "Mar-2008", "Jun-2012", "Feb-2005"] * 30,
            "issue_d": ["Dec-2014"] * 120,
            "inq_last_6mths": [0, 1, 3, 1] * 30,
            "mths_since_last_delinq": [None, 30.0, 10.0, None] * 30,
            "mths_since_last_record": [None] * 120,
            "open_acc": [10, 9, 5, 8] * 30,
            "pub_rec": [0, 0, 1, 0] * 30,
            "revol_bal": [5000, 14500, 25000, 8000] * 30,
            "revol_util": [25.0, 62.0, 88.0, 40.0] * 30,
            "total_acc": [24, 21, 10, 18] * 30,
            "mort_acc": [2, 0, 0, 1] * 30,
            "pub_rec_bankruptcies": [0, 0, 1, 0] * 30,
            "application_type": ["Individual"] * 120,
            "bad": [0, 0, 1, 1] * 30,
        }
    )
    from scorecard.data.clean import prepare_pre_split

    pre = prepare_pre_split(df, cfg)
    cleaner = Cleaner(cfg).fit(pre)
    cleaned = cleaner.transform(pre)
    cleaner.save(tmp_art)

    X = cleaned.drop(columns=["bad"])
    y = cleaned["bad"]
    binner = WoEBinner(cfg).fit(X, y)
    binner.save(tmp_art)
    X_woe = binner.transform(X)
    feats = ["dti", "revol_util", "annual_inc", "inq_last_6mths"]
    sc = ScorecardModel(cfg).fit(X_woe, y, binner, feats)
    sc.save(tmp_art)

    ch = ChallengerModel(cfg).fit(
        X, y, X, y, use_monotone_constraints=False, tune_hyperparams=False
    )
    ch.save(tmp_art)

    (tmp_art / "reports").mkdir(exist_ok=True)
    (tmp_art / "reports" / "metrics.json").write_text(
        json.dumps({"scorecard": {}}), encoding="utf-8"
    )
    (tmp_art / "model_info.json").write_text(
        json.dumps({"model_version": "1.0.0", "variables": feats, "scaling": sc.scaling.to_dict()}),
        encoding="utf-8",
    )
    return tmp_art


@pytest.fixture()
def client(synthetic_artifacts: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("SCORECARD_ARTIFACTS_DIR", str(synthetic_artifacts))
    cfg_path = Path(__file__).resolve().parents[2] / "config.yaml"
    monkeypatch.setenv("SCORECARD_CONFIG", str(cfg_path))
    app.state.service = ScorecardService.from_env()
    return TestClient(app)


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_score_valid_and_challenger(client: TestClient) -> None:
    resp = client.post("/score", json=SAMPLE_APPLICANT)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "scorecard"
    assert 300 <= body["score"] <= 900
    assert 0.0 < body["probability_of_default"] < 1.0
    assert body["risk_band"] in {"A", "B", "C", "D", "E"}
    assert len(body["reason_codes"]) <= 4

    resp_ch = client.post("/score?model=challenger", json=SAMPLE_APPLICANT)
    assert resp_ch.status_code == 200
    assert resp_ch.json()["model"] == "challenger"


def test_score_missing_optional_fields(client: TestClient) -> None:
    minimal = {
        "loan_amnt": 10000,
        "home_ownership": "RENT",
        "annual_inc": 55000,
        "verification_status": "Verified",
        "purpose": "debt_consolidation",
        "addr_state": "NY",
        "dti": 15.0,
    }
    resp = client.post("/score", json=minimal)
    assert resp.status_code == 200
    assert "score" in resp.json()


def test_score_invalid_input_returns_422(client: TestClient) -> None:
    bad_payload = {**SAMPLE_APPLICANT, "loan_amnt": -500, "addr_state": "INVALID"}
    resp = client.post("/score", json=bad_payload)
    assert resp.status_code == 422


def test_batch_score_and_reports(client: TestClient) -> None:
    resp = client.post("/score/batch", json={"applicants": [SAMPLE_APPLICANT, SAMPLE_APPLICANT]})
    assert resp.status_code == 200
    assert len(resp.json()) == 2

    rep_ok = client.get("/reports/metrics")
    assert rep_ok.status_code == 200

    rep_404 = client.get("/reports/does_not_exist")
    assert rep_404.status_code == 404


def test_train_serve_parity_on_real_test_rows(client: TestClient) -> None:
    root = Path(__file__).resolve().parents[2]
    parity_path = root / "artifacts" / "test_sample_rows.json"
    if not parity_path.exists():
        pytest.skip("Real training artifacts not generated yet")

    rows = json.loads(parity_path.read_text(encoding="utf-8"))
    for row in rows:
        inp = row["input"]
        payload = {
            "loan_amnt": inp["loan_amnt"],
            "installment": inp.get("installment"),
            "emp_length": inp.get("emp_length"),
            "home_ownership": inp["home_ownership"],
            "annual_inc": inp["annual_inc"],
            "verification_status": inp["verification_status"],
            "purpose": inp["purpose"],
            "addr_state": inp["addr_state"],
            "dti": inp["dti"],
            "delinq_2yrs": inp.get("delinq_2yrs"),
            "earliest_cr_line": inp.get("earliest_cr_line"),
            "issue_d": inp.get("issue_d"),
            "inq_last_6mths": inp.get("inq_last_6mths"),
            "mths_since_last_delinq": inp.get("mths_since_last_delinq"),
            "mths_since_last_record": inp.get("mths_since_last_record"),
            "open_acc": inp.get("open_acc"),
            "pub_rec": inp.get("pub_rec"),
            "revol_bal": inp.get("revol_bal"),
            "revol_util": inp.get("revol_util"),
            "total_acc": inp.get("total_acc"),
            "mort_acc": inp.get("mort_acc"),
            "pub_rec_bankruptcies": inp.get("pub_rec_bankruptcies"),
            "application_type": inp.get("application_type"),
        }
        resp = client.post("/score", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["score"] == int(round(row["scorecard_score"]))
        assert math.isclose(body["probability_of_default"], row["scorecard_pd"], abs_tol=1e-4)
