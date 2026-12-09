import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { StatusWrapper, useReport } from '../hooks.jsx';

export function OverviewSection() {
  const metricsRes = useReport('/reports/metrics');
  const infoRes = useReport('/model-info');
  const distRes = useReport('/reports/score_distribution');

  const m = metricsRes.data;
  const info = infoRes.data;

  return (
    <div className="grid" style={{ gap: '1.25rem' }}>
      <StatusWrapper loading={metricsRes.loading || infoRes.loading} error={metricsRes.error || infoRes.error} label="overview metrics">
        {m && info && (
          <>
            <div className="grid grid-4">
              <div className="card">
                <div className="metric-label">Scorecard Test AUC</div>
                <div className="metric-value">{m.scorecard.test.auc.toFixed(4)}</div>
                <div className="metric-sub">
                  Gini: {m.scorecard.test.gini.toFixed(4)} | KS: {m.scorecard.test.ks.toFixed(4)}
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Challenger Test AUC</div>
                <div className="metric-value">{m.challenger.test.auc.toFixed(4)}</div>
                <div className="metric-sub">
                  Gini: {m.challenger.test.gini.toFixed(4)} | KS: {m.challenger.test.ks.toFixed(4)}
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Out-of-Time Splits</div>
                <div className="metric-value">{info.sample_sizes.test.toLocaleString()}</div>
                <div className="metric-sub">
                  Train ({info.train_years.join(',')}): {info.sample_sizes.train.toLocaleString()} | Valid ({info.valid_years.join(',')}): {info.sample_sizes.valid.toLocaleString()}
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Resolved Bad Rate (Test)</div>
                <div className="metric-value">{(m.splits.test.bad_rate * 100).toFixed(2)}%</div>
                <div className="metric-sub">
                  Train: {(m.splits.train.bad_rate * 100).toFixed(2)}% | Valid: {(m.splits.valid.bad_rate * 100).toFixed(2)}%
                </div>
              </div>
            </div>

            <div className="card">
              <h2>Model Performance Across Splits &amp; Ablations</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Split</th>
                      <th>AUC</th>
                      <th>Gini</th>
                      <th>KS</th>
                      <th>Brier</th>
                      <th>Log Loss</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ['WoE Scorecard', 'scorecard'],
                      ['LightGBM (Monotonic)', 'challenger'],
                      ['LightGBM (Unconstrained)', 'challenger_unconstrained'],
                    ].flatMap(([label, key]) =>
                      ['train', 'valid', 'test'].map((sp) => (
                        <tr key={`${key}-${sp}`}>
                          <td>{label}</td>
                          <td>{sp}</td>
                          <td>{m[key][sp].auc.toFixed(4)}</td>
                          <td>{m[key][sp].gini.toFixed(4)}</td>
                          <td>{m[key][sp].ks.toFixed(4)}</td>
                          <td>{m[key][sp].brier.toFixed(4)}</td>
                          <td>{m[key][sp].log_loss.toFixed(4)}</td>
                        </tr>
                      ))
                    )}
                    {m.ablations?.with_fico && (
                      <tr>
                        <td>Ablation: Scorecard + FICO</td>
                        <td>test</td>
                        <td>{m.ablations.with_fico.scorecard.test.auc.toFixed(4)}</td>
                        <td>{m.ablations.with_fico.scorecard.test.gini.toFixed(4)}</td>
                        <td>{m.ablations.with_fico.scorecard.test.ks.toFixed(4)}</td>
                        <td>{m.ablations.with_fico.scorecard.test.brier.toFixed(4)}</td>
                        <td>{m.ablations.with_fico.scorecard.test.log_loss.toFixed(4)}</td>
                      </tr>
                    )}
                    {m.ablations?.with_lc_grade && (
                      <tr>
                        <td>Ablation: Scorecard + LC Grade</td>
                        <td>test</td>
                        <td>{m.ablations.with_lc_grade.scorecard.test.auc.toFixed(4)}</td>
                        <td>{m.ablations.with_lc_grade.scorecard.test.gini.toFixed(4)}</td>
                        <td>{m.ablations.with_lc_grade.scorecard.test.ks.toFixed(4)}</td>
                        <td>{m.ablations.with_lc_grade.scorecard.test.brier.toFixed(4)}</td>
                        <td>{m.ablations.with_lc_grade.scorecard.test.log_loss.toFixed(4)}</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </StatusWrapper>

      <StatusWrapper loading={distRes.loading} error={distRes.error} label="score distribution">
        {distRes.data && (
          <div className="card">
            <h2>Test Score Distribution (Good vs. Bad Share)</h2>
            <div style={{ width: '100%', height: 320 }}>
              <ResponsiveContainer>
                <BarChart data={distRes.data.bins}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} interval={2} />
                  <YAxis tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} />
                  <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(2)}%`} />
                  <Legend />
                  <Bar dataKey="good_pct" name="Good Share" fill="#2563eb" opacity={0.75} />
                  <Bar dataKey="bad_pct" name="Bad Share" fill="#dc2626" opacity={0.75} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </StatusWrapper>
    </div>
  );
}

export function ComparisonSection() {
  const rocRes = useReport('/reports/roc');
  const ksRes = useReport('/reports/ks');

  // Interpolate both ROC curves onto a uniform FPR grid [0..1] for clean Recharts rendering
  const rocData = React.useMemo(() => {
    if (!rocRes.data) return [];
    const interpTpr = (pts, targetFpr) => {
      if (!pts || pts.length === 0) return 0;
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].fpr >= targetFpr) {
          const span = pts[i].fpr - pts[i - 1].fpr;
          const t = span > 0 ? (targetFpr - pts[i - 1].fpr) / span : 0;
          return pts[i - 1].tpr + t * (pts[i].tpr - pts[i - 1].tpr);
        }
      }
      return pts[pts.length - 1].tpr;
    };
    return Array.from({ length: 101 }, (_, idx) => {
      const fpr = idx / 100;
      return {
        fpr: Number(fpr.toFixed(2)),
        scorecard_tpr: Number(interpTpr(rocRes.data.scorecard, fpr).toFixed(4)),
        challenger_tpr: Number(interpTpr(rocRes.data.challenger, fpr).toFixed(4)),
        diagonal: Number(fpr.toFixed(2)),
      };
    });
  }, [rocRes.data]);

  return (
    <div className="grid grid-2">
      <StatusWrapper loading={rocRes.loading} error={rocRes.error} label="ROC curves">
        {rocRes.data && (
          <div className="card">
            <h2>ROC Curve (Test Set)</h2>
            <div style={{ width: '100%', height: 330 }}>
              <ResponsiveContainer>
                <LineChart data={rocData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="fpr" type="number" domain={[0, 1]} label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -4 }} />
                  <YAxis type="number" domain={[0, 1]} label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft' }} />
                  <Tooltip />
                  <Legend />
                  <Line dataKey="diagonal" name="Random" stroke="#94a3b8" strokeDasharray="4 4" dot={false} strokeWidth={1.5} />
                  <Line dataKey="scorecard_tpr" name="Scorecard" stroke="#2563eb" dot={false} strokeWidth={2.5} />
                  <Line dataKey="challenger_tpr" name="Challenger (LightGBM)" stroke="#16a34a" dot={false} strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </StatusWrapper>

      <StatusWrapper loading={ksRes.loading} error={ksRes.error} label="KS curve">
        {ksRes.data && (
          <div className="card">
            <h2>
              Scorecard KS Curve (Max KS = {(ksRes.data.scorecard_ks * 100).toFixed(2)}% at score {ksRes.data.scorecard_ks_at})
            </h2>
            <div style={{ width: '100%', height: 330 }}>
              <ResponsiveContainer>
                <LineChart data={ksRes.data.scorecard}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="score" />
                  <YAxis domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(2)}%`} />
                  <Legend />
                  <ReferenceLine x={ksRes.data.scorecard_ks_at} stroke="#d97706" strokeDasharray="4 4" label="Max KS" />
                  <Line dataKey="cum_bad" name="Cum. Bad %" stroke="#dc2626" dot={false} strokeWidth={2} />
                  <Line dataKey="cum_good" name="Cum. Good %" stroke="#2563eb" dot={false} strokeWidth={2} />
                  <Line dataKey="ks" name="|Bad - Good|" stroke="#d97706" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </StatusWrapper>
    </div>
  );
}

export function CalibrationSection() {
  const calRes = useReport('/reports/calibration');
  const sc = calRes.data?.scorecard;

  const combined = React.useMemo(() => {
    if (!sc) return [];
    const before = sc.test_before.reliability_bins || [];
    const after = sc.test_after.reliability_bins || [];
    return before.map((b, idx) => ({
      bin: b.bin,
      pred_before: b.mean_predicted_pd,
      obs_before: b.observed_bad_rate,
      pred_after: after[idx]?.mean_predicted_pd,
      obs_after: after[idx]?.observed_bad_rate,
    }));
  }, [sc]);

  return (
    <StatusWrapper loading={calRes.loading} error={calRes.error} label="calibration report">
      {sc && (
        <div className="grid" style={{ gap: '1rem' }}>
          <div className="grid grid-2">
            <div className="card">
              <h3>Before Calibration (Test)</h3>
              <p className="metric-sub">
                Brier: {sc.test_before.brier.toFixed(5)} | Log Loss: {sc.test_before.log_loss.toFixed(5)} | Slope: {sc.test_before.calibration_slope.toFixed(3)} | Intercept: {sc.test_before.calibration_intercept.toFixed(3)}
              </p>
            </div>
            <div className="card">
              <h3>After {sc.chosen_method} Calibration (Test)</h3>
              <p className="metric-sub">
                Brier: {sc.test_after.brier.toFixed(5)} | Log Loss: {sc.test_after.log_loss.toFixed(5)} | Slope: {sc.test_after.calibration_slope.toFixed(3)} | Intercept: {sc.test_after.calibration_intercept.toFixed(3)}
              </p>
            </div>
          </div>

          <div className="card">
            <h2>Reliability Plot (Predicted PD vs. Observed Bad Rate by Decile)</h2>
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <LineChart data={combined}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="bin" label={{ value: 'Risk Decile (Low -> High PD)', position: 'insideBottom', offset: -4 }} />
                  <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(2)}%`} />
                  <Legend />
                  <Line dataKey="obs_before" name="Observed Bad Rate" stroke="#0f172a" strokeWidth={2.5} />
                  <Line dataKey="pred_before" name="Predicted PD (Before)" stroke="#dc2626" strokeDasharray="4 4" strokeWidth={2} />
                  <Line dataKey="pred_after" name="Predicted PD (After)" stroke="#16a34a" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </StatusWrapper>
  );
}
