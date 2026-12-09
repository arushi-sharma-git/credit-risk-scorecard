import React, { useState } from 'react';
import { StatusWrapper, useReport } from '../hooks.jsx';

export function StabilitySection() {
  const { data, loading, error } = useReport('/reports/psi');

  return (
    <StatusWrapper loading={loading} error={error} label="PSI stability report">
      {data && (
        <div className="card">
          <h2>Population Stability Index (PSI) — Train Reference vs. Validation &amp; Test</h2>
          <p className="metric-sub">
            Thresholds: Stable (&lt; {data.thresholds.warn}) | Warning ({data.thresholds.warn}–{data.thresholds.alert}) | Alert (&ge; {data.thresholds.alert})
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Variable</th>
                  <th>Type</th>
                  <th>PSI (Train vs Valid)</th>
                  <th>Valid Status</th>
                  <th>PSI (Train vs Test)</th>
                  <th>Test Status</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.variable}>
                    <td><strong>{item.variable}</strong></td>
                    <td>{item.type}</td>
                    <td>{item.psi_valid.toFixed(4)}</td>
                    <td>
                      <span className={`badge badge-${item.status_valid}`}>{item.status_valid}</span>
                    </td>
                    <td>{item.psi_test.toFixed(4)}</td>
                    <td>
                      <span className={`badge badge-${item.status_test}`}>{item.status_test}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </StatusWrapper>
  );
}

export function ScorecardTableSection() {
  const { data, loading, error } = useReport('/reports/scorecard');
  const [query, setQuery] = useState('');

  const features = React.useMemo(() => {
    if (!data?.points_table) return [];
    return Object.keys(data.points_table).filter((f) =>
      f.toLowerCase().includes(query.trim().toLowerCase())
    );
  }, [data, query]);

  return (
    <StatusWrapper loading={loading} error={error} label="scorecard points table">
      {data && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem', marginBottom: '0.85rem' }}>
            <div>
              <h2 style={{ margin: 0 }}>Scorecard Points Table</h2>
              <span className="metric-sub">
                Base Score: {data.scaling.base_score} | Base Odds: {data.scaling.base_odds}:1 | PDO: {data.scaling.pdo} | Intercept: {data.intercept.toFixed(4)}
              </span>
            </div>
            <input
              type="search"
              aria-label="Filter scorecard variables"
              placeholder="Filter variable..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ padding: '0.45rem 0.7rem', borderRadius: 6, border: '1px solid var(--border)', background: 'var(--bg)', color: 'var(--text)' }}
            />
          </div>

          {features.map((feat, idx) => (
            <details className="var-panel" key={feat} open={idx < 2}>
              <summary>
                {feat} (β = {data.coefficients[feat].toFixed(4)} | {data.points_table[feat].length} bins)
              </summary>
              <div className="table-wrap" style={{ marginTop: '0.5rem' }}>
                <table>
                  <thead>
                    <tr>
                      <th>Bin</th>
                      <th>Count</th>
                      <th>Bad Rate</th>
                      <th>WoE</th>
                      <th>IV</th>
                      <th>Points (Exact)</th>
                      <th>Points (Rounded)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.points_table[feat].map((row) => (
                      <tr key={row.bin_label}>
                        <td>{row.bin_label}</td>
                        <td>{row.count.toLocaleString()}</td>
                        <td>{(row.bad_rate * 100).toFixed(2)}%</td>
                        <td>{row.woe.toFixed(4)}</td>
                        <td>{row.iv_contribution.toFixed(4)}</td>
                        <td>{row.points.toFixed(2)}</td>
                        <td><strong>{row.points_rounded}</strong></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          ))}
        </div>
      )}
    </StatusWrapper>
  );
}

export function StrategySection() {
  const { data, loading, error } = useReport('/reports/strategy');

  return (
    <StatusWrapper loading={loading} error={error} label="cutoff strategy">
      {data && (
        <div className="grid" style={{ gap: '1rem' }}>
          <div className="card">
            <h2>Approval Rate vs. Portfolio Bad Rate (Test Set, Baseline Bad Rate: {(data.baseline_bad_rate * 100).toFixed(2)}%)</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Target Approval</th>
                    <th>Score Cutoff</th>
                    <th>Approved Loans</th>
                    <th>Approved Bad Rate</th>
                    <th>Rejected Bad Rate</th>
                    <th>Bads Avoided</th>
                  </tr>
                </thead>
                <tbody>
                  {data.cutoffs.map((c) => (
                    <tr key={c.target_approval_rate}>
                      <td><strong>{(c.target_approval_rate * 100).toFixed(0)}%</strong></td>
                      <td>{c.score_cutoff.toFixed(1)}</td>
                      <td>{c.approved_count.toLocaleString()}</td>
                      <td>{(c.bad_rate_approved * 100).toFixed(2)}%</td>
                      <td>{(c.bad_rate_rejected * 100).toFixed(2)}%</td>
                      <td>{c.bads_avoided.toLocaleString()} ({(c.bads_avoided_pct * 100).toFixed(1)}%)</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <h2>Score Band Analysis (Deciles)</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Band</th>
                    <th>Score Range</th>
                    <th>Volume</th>
                    <th>Bad Count</th>
                    <th>Bad Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {data.score_bands.map((b) => (
                    <tr key={b.band}>
                      <td>{b.band}</td>
                      <td>{b.min_score} – {b.max_score}</td>
                      <td>{b.count.toLocaleString()}</td>
                      <td>{b.bad_count.toLocaleString()}</td>
                      <td>{(b.bad_rate * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </StatusWrapper>
  );
}

export function FairnessSection() {
  const { data, loading, error } = useReport('/reports/fairness');

  return (
    <StatusWrapper loading={loading} error={error} label="fairness check">
      {data && (
        <div className="grid" style={{ gap: '1rem' }}>
          <div className="notice" role="note">
            <strong>Important Limitation:</strong> {data.limitation_note}
          </div>

          {Object.entries(data.dimensions).map(([dim, rows]) => (
            <div className="card" key={dim}>
              <h3>Proxy Dimension: {dim} (Cutoff = {data.score_cutoff})</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Group</th>
                      <th>Count</th>
                      <th>Approval Rate</th>
                      <th>Observed Bad Rate</th>
                      <th>Adverse Impact Ratio</th>
                      <th>80% Rule Flag</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.group}>
                        <td>{r.group}</td>
                        <td>{r.count.toLocaleString()}</td>
                        <td>{(r.approval_rate * 100).toFixed(2)}%</td>
                        <td>{(r.observed_bad_rate * 100).toFixed(2)}%</td>
                        <td>{r.adverse_impact_ratio.toFixed(3)}</td>
                        <td>
                          <span className={`badge ${r.below_80_pct_rule ? 'badge-alert' : 'badge-stable'}`}>
                            {r.below_80_pct_rule ? 'Below 0.80' : 'Pass'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}
    </StatusWrapper>
  );
}
