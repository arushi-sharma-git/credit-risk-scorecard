import React, { useState } from 'react';
import { postScore } from '../api.js';

const DEFAULT_FORM = {
  loan_amnt: 12000,
  installment: 400,
  emp_length: '5 years',
  home_ownership: 'RENT',
  annual_inc: 65000,
  verification_status: 'Verified',
  purpose: 'debt_consolidation',
  addr_state: 'CA',
  dti: 18.5,
  delinq_2yrs: 0,
  earliest_cr_line: '2008-03',
  inq_last_6mths: 1,
  mths_since_last_delinq: '',
  open_acc: 9,
  pub_rec: 0,
  revol_bal: 14500,
  revol_util: 62.0,
  total_acc: 21,
  mort_acc: 0,
  pub_rec_bankruptcies: 0,
  application_type: 'Individual',
};

export function ScoreApplicantSection() {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [modelType, setModelType] = useState('scorecard');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const updateField = (key, val) => setForm((prev) => ({ ...prev, [key]: val }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const payload = {
        ...form,
        loan_amnt: Number(form.loan_amnt),
        installment: form.installment === '' ? null : Number(form.installment),
        annual_inc: Number(form.annual_inc),
        dti: Number(form.dti),
        delinq_2yrs: form.delinq_2yrs === '' ? null : Number(form.delinq_2yrs),
        inq_last_6mths: form.inq_last_6mths === '' ? null : Number(form.inq_last_6mths),
        mths_since_last_delinq:
          form.mths_since_last_delinq === '' ? null : Number(form.mths_since_last_delinq),
        open_acc: form.open_acc === '' ? null : Number(form.open_acc),
        pub_rec: form.pub_rec === '' ? null : Number(form.pub_rec),
        revol_bal: form.revol_bal === '' ? null : Number(form.revol_bal),
        revol_util: form.revol_util === '' ? null : Number(form.revol_util),
        total_acc: form.total_acc === '' ? null : Number(form.total_acc),
        mort_acc: form.mort_acc === '' ? null : Number(form.mort_acc),
        pub_rec_bankruptcies:
          form.pub_rec_bankruptcies === '' ? null : Number(form.pub_rec_bankruptcies),
      };
      const res = await postScore(payload, modelType);
      setResult(res);
    } catch (err) {
      setError(err.message || 'Scoring failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-2">
      <form className="card" onSubmit={handleSubmit}>
        <h2>Score an Applicant</h2>
        <div className="form-grid">
          <div className="field">
            <label htmlFor="model-select">Model</label>
            <select
              id="model-select"
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
            >
              <option value="scorecard">WoE Scorecard</option>
              <option value="challenger">LightGBM Challenger</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="loan_amnt">Loan Amount ($)</label>
            <input
              id="loan_amnt"
              type="number"
              required
              value={form.loan_amnt}
              onChange={(e) => updateField('loan_amnt', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="installment">Installment ($)</label>
            <input
              id="installment"
              type="number"
              value={form.installment}
              onChange={(e) => updateField('installment', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="annual_inc">Annual Income ($)</label>
            <input
              id="annual_inc"
              type="number"
              required
              value={form.annual_inc}
              onChange={(e) => updateField('annual_inc', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="dti">DTI (%)</label>
            <input
              id="dti"
              type="number"
              step="0.1"
              required
              value={form.dti}
              onChange={(e) => updateField('dti', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="revol_util">Revolving Util (%)</label>
            <input
              id="revol_util"
              type="number"
              step="0.1"
              value={form.revol_util}
              onChange={(e) => updateField('revol_util', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="revol_bal">Revolving Balance ($)</label>
            <input
              id="revol_bal"
              type="number"
              value={form.revol_bal}
              onChange={(e) => updateField('revol_bal', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="emp_length">Employment Length</label>
            <select
              id="emp_length"
              value={form.emp_length}
              onChange={(e) => updateField('emp_length', e.target.value)}
            >
              <option value="< 1 year">&lt; 1 year</option>
              <option value="1 year">1 year</option>
              <option value="2 years">2 years</option>
              <option value="3 years">3 years</option>
              <option value="5 years">5 years</option>
              <option value="10+ years">10+ years</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="home_ownership">Home Ownership</label>
            <select
              id="home_ownership"
              value={form.home_ownership}
              onChange={(e) => updateField('home_ownership', e.target.value)}
            >
              <option value="MORTGAGE">MORTGAGE</option>
              <option value="RENT">RENT</option>
              <option value="OWN">OWN</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="verification_status">Verification Status</label>
            <select
              id="verification_status"
              value={form.verification_status}
              onChange={(e) => updateField('verification_status', e.target.value)}
            >
              <option value="Not Verified">Not Verified</option>
              <option value="Source Verified">Source Verified</option>
              <option value="Verified">Verified</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="purpose">Loan Purpose</label>
            <select
              id="purpose"
              value={form.purpose}
              onChange={(e) => updateField('purpose', e.target.value)}
            >
              <option value="debt_consolidation">debt_consolidation</option>
              <option value="credit_card">credit_card</option>
              <option value="home_improvement">home_improvement</option>
              <option value="major_purchase">major_purchase</option>
              <option value="small_business">small_business</option>
              <option value="other">other</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="addr_state">State (2-letter)</label>
            <input
              id="addr_state"
              maxLength={2}
              required
              value={form.addr_state}
              onChange={(e) => updateField('addr_state', e.target.value.toUpperCase())}
            />
          </div>
          <div className="field">
            <label htmlFor="earliest_cr_line">Earliest Credit Line (YYYY-MM)</label>
            <input
              id="earliest_cr_line"
              value={form.earliest_cr_line}
              onChange={(e) => updateField('earliest_cr_line', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="inq_last_6mths">Inquiries (6m)</label>
            <input
              id="inq_last_6mths"
              type="number"
              value={form.inq_last_6mths}
              onChange={(e) => updateField('inq_last_6mths', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="delinq_2yrs">Delinquencies (2y)</label>
            <input
              id="delinq_2yrs"
              type="number"
              value={form.delinq_2yrs}
              onChange={(e) => updateField('delinq_2yrs', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mths_since_last_delinq">Months Since Delinq (optional)</label>
            <input
              id="mths_since_last_delinq"
              type="number"
              placeholder="Never"
              value={form.mths_since_last_delinq}
              onChange={(e) => updateField('mths_since_last_delinq', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="open_acc">Open Accounts</label>
            <input
              id="open_acc"
              type="number"
              value={form.open_acc}
              onChange={(e) => updateField('open_acc', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="total_acc">Total Accounts</label>
            <input
              id="total_acc"
              type="number"
              value={form.total_acc}
              onChange={(e) => updateField('total_acc', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mort_acc">Mortgage Accounts</label>
            <input
              id="mort_acc"
              type="number"
              value={form.mort_acc}
              onChange={(e) => updateField('mort_acc', e.target.value)}
            />
          </div>
        </div>
        <div style={{ marginTop: '1rem' }}>
          <button type="submit" className="primary-btn" disabled={loading}>
            {loading ? 'Scoring...' : 'Calculate Credit Score'}
          </button>
        </div>
      </form>

      <div className="card">
        <h2>Scoring Decision &amp; Reason Codes</h2>
        {error && (
          <div className="error-box" role="alert">
            {error}
          </div>
        )}
        {!result && !error && (
          <p className="metric-sub">Submit the applicant form to compute credit score, PD, risk band, and top adverse action reason codes.</p>
        )}
        {result && (
          <div>
            <div className="grid grid-2" style={{ marginBottom: '1rem' }}>
              <div className="card" style={{ background: 'var(--surface-alt)' }}>
                <div className="metric-label">Credit Score ({result.model})</div>
                <div className="metric-value">{result.score}</div>
                <div className="metric-sub">Risk Band: <strong>{result.risk_band}</strong></div>
              </div>
              <div className="card" style={{ background: 'var(--surface-alt)' }}>
                <div className="metric-label">Probability of Default</div>
                <div className="metric-value">{(result.probability_of_default * 100).toFixed(2)}%</div>
                <div className="metric-sub">Model v{result.model_version}</div>
              </div>
            </div>

            <h3>Top Adverse Reason Codes</h3>
            {result.reason_codes.length === 0 ? (
              <p className="metric-sub">No adverse risk drivers (applicant is in optimal bins).</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Reason</th>
                    <th>Points Impact</th>
                  </tr>
                </thead>
                <tbody>
                  {result.reason_codes.map((rc) => (
                    <tr key={rc.feature}>
                      <td><code>{rc.feature}</code></td>
                      <td>{rc.reason}</td>
                      <td><strong>-{rc.points_lost.toFixed(1)}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
