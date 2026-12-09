import React from 'react';
import { Target, AlertCircle } from 'lucide-react';

export default function ForecastPage({ research, forecastHistory }) {
  if (!research) return <div className="card">Select a company to view forecast.</div>;
  const { forecast } = research;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title" style={{ fontSize: '1.2rem' }}>
            <Target size={20} color="var(--accent)" /> 4-Week Benchmark Outperformance Forecast
          </h2>
          <span className={`badge ${forecast.direction.includes('Outperform') ? 'badge-green' : forecast.direction.includes('Underperform') ? 'badge-red' : 'badge-amber'}`}>
            {forecast.direction}
          </span>
        </div>

        <div className="grid-4" style={{ marginBottom: '16px' }}>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Outperform Probability</div>
            <div className="metric-value" style={{ color: 'var(--accent)' }}>
              {forecast.probability_outperform_pct}%
            </div>
            <div className="muted" style={{ fontSize: '0.76rem' }}>vs {forecast.benchmark_name}</div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Forecast Window</div>
            <div style={{ fontWeight: 600, marginTop: '6px' }}>{forecast.timeframe}</div>
            <div className="muted" style={{ fontSize: '0.76rem' }}>{forecast.start_date} → {forecast.end_date}</div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Stock 4W Momentum</div>
            <div className={`metric-value ${forecast.stock_recent_4w_return_pct >= 0 ? 'text-green' : 'text-red'}`}>
              {forecast.stock_recent_4w_return_pct >= 0 ? '+' : ''}{forecast.stock_recent_4w_return_pct}%
            </div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">NIFTY 50 4W Return</div>
            <div className={`metric-value ${forecast.nifty_recent_4w_return_pct >= 0 ? 'text-green' : 'text-red'}`}>
              {forecast.nifty_recent_4w_return_pct >= 0 ? '+' : ''}{forecast.nifty_recent_4w_return_pct}%
            </div>
            {forecast.backtest_directional_accuracy_pct != null && (
              <div className="muted" style={{ fontSize: '0.75rem', marginTop: '4px' }}>
                90D Backtest Match: {forecast.backtest_directional_accuracy_pct}% ({forecast.backtest_sample_windows} windows)
              </div>
            )}
          </div>
        </div>

        <p style={{ fontSize: '0.92rem' }}><strong>Supporting Reasoning:</strong> {forecast.supporting_reasoning}</p>
        <p className="muted" style={{ fontSize: '0.82rem' }}>
          <strong>Outperformance Definition:</strong> {forecast.outperformance_definition}
        </p>

        <div className="grid-3" style={{ marginTop: '14px' }}>
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--green)' }}>Positive Indicators</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {forecast.positive_indicators.map((p, i) => <li key={i}>{p}</li>)}
            </ul>
          </div>
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--amber)' }}>Negative Indicators</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {forecast.negative_indicators.map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          </div>
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--red)' }}>Key Risks</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {forecast.key_risks.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          </div>
        </div>

        <div className="warning-banner" style={{ marginTop: '16px', marginBottom: 0 }}>
          <AlertCircle size={14} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
          <strong>Uncertainty &amp; Calibration Disclosure:</strong> {forecast.uncertainty_disclosure} {forecast.calibration_note}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Stored Forecast History</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Symbol</th>
                <th>Direction</th>
                <th>Probability</th>
                <th>Window</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {(forecastHistory || []).map((f) => (
                <tr key={f.forecast_id}>
                  <td><code>{f.forecast_id}</code></td>
                  <td><strong>{f.symbol}</strong></td>
                  <td>{f.direction}</td>
                  <td>{f.probability_outperform_pct}%</td>
                  <td className="muted">{f.start_date} → {f.end_date}</td>
                  <td><span className="badge badge-blue">{f.outcome_status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
