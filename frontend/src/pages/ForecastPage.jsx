import React, { useState } from 'react';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';
import { Doughnut } from 'react-chartjs-2';
import { Target, AlertCircle } from 'lucide-react';

ChartJS.register(ArcElement, Tooltip, Legend);

export default function ForecastPage({ research, forecastHistory }) {
  const [driverTab, setDriverTab] = useState('positive');

  if (!research) return <div className="card">Select a company to view forecast.</div>;
  const { forecast } = research;
  const prob = forecast.probability_outperform_pct;

  const gaugeData = {
    labels: ['Outperform Probability', 'Remaining Uncertainty'],
    datasets: [
      {
        data: [prob, Math.max(0, 100 - prob)],
        backgroundColor: [
          prob >= 55 ? '#10b981' : prob <= 45 ? '#f43f5e' : '#f59e0b',
          'rgba(31, 41, 55, 0.85)',
        ],
        borderWidth: 0,
      },
    ],
  };

  const gaugeOpts = {
    rotation: -90,
    circumference: 180,
    cutout: '72%',
    plugins: { legend: { display: false } },
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title" style={{ fontSize: '1.15rem' }}>
              <Target size={19} color="var(--accent)" /> 4-Week NIFTY 50 Outperformance Gauge
            </h2>
            <span className={`badge ${forecast.direction.includes('Outperform') ? 'badge-green' : forecast.direction.includes('Underperform') ? 'badge-red' : 'badge-amber'}`}>
              {forecast.direction}
            </span>
          </div>

          <div style={{ maxWidth: '250px', margin: '0 auto', position: 'relative', textAlign: 'center' }}>
            <Doughnut data={gaugeData} options={gaugeOpts} />
            <div style={{ marginTop: '-48px', marginBottom: '16px' }}>
              <div className="metric-value" style={{ color: 'var(--accent)', fontSize: '2rem' }}>{prob}%</div>
              <div className="muted" style={{ fontSize: '0.76rem' }}>{forecast.start_date} → {forecast.end_date}</div>
            </div>
          </div>

          <div className="grid-2" style={{ marginTop: '8px' }}>
            <div style={{ background: 'var(--bg)', padding: '10px', borderRadius: '8px' }}>
              <div className="metric-label">Stock 4W Momentum</div>
              <div className={`metric-value ${forecast.stock_recent_4w_return_pct >= 0 ? 'text-green' : 'text-red'}`} style={{ fontSize: '1.25rem' }}>
                {forecast.stock_recent_4w_return_pct >= 0 ? '+' : ''}{forecast.stock_recent_4w_return_pct}%
              </div>
            </div>
            <div style={{ background: 'var(--bg)', padding: '10px', borderRadius: '8px' }}>
              <div className="metric-label">NIFTY 50 4W Return</div>
              <div className={`metric-value ${forecast.nifty_recent_4w_return_pct >= 0 ? 'text-green' : 'text-red'}`} style={{ fontSize: '1.25rem' }}>
                {forecast.nifty_recent_4w_return_pct >= 0 ? '+' : ''}{forecast.nifty_recent_4w_return_pct}%
              </div>
            </div>
          </div>
          {forecast.backtest_directional_accuracy_pct != null && (
            <div className="muted" style={{ fontSize: '0.78rem', marginTop: '10px' }}>
              90-Day Rolling Backtest Match: <strong>{forecast.backtest_directional_accuracy_pct}%</strong> across {forecast.backtest_sample_windows} windows
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Forecast Drivers &amp; Risks</h3>
          </div>
          <p style={{ fontSize: '0.88rem', marginTop: 0 }}>{forecast.supporting_reasoning}</p>

          <div className="pill-group" style={{ marginBottom: '12px' }}>
            {[
              { id: 'positive', label: `Positive (${forecast.positive_indicators.length})` },
              { id: 'negative', label: `Drags (${forecast.negative_indicators.length})` },
              { id: 'risks', label: `Risks (${forecast.key_risks.length})` },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                className={`pill-btn ${driverTab === t.id ? 'active' : ''}`}
                onClick={() => setDriverTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          {driverTab === 'positive' && (
            <ul className="list-clean" style={{ fontSize: '0.85rem' }}>
              {forecast.positive_indicators.map((p, i) => <li key={i}>{p}</li>)}
            </ul>
          )}
          {driverTab === 'negative' && (
            <ul className="list-clean" style={{ fontSize: '0.85rem' }}>
              {forecast.negative_indicators.map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          )}
          {driverTab === 'risks' && (
            <ul className="list-clean" style={{ fontSize: '0.85rem' }}>
              {forecast.key_risks.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          )}

          <div className="warning-banner" style={{ marginTop: '14px', marginBottom: 0, fontSize: '0.78rem' }}>
            <AlertCircle size={13} style={{ verticalAlign: 'middle', marginRight: '5px' }} />
            {forecast.uncertainty_disclosure}
          </div>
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
