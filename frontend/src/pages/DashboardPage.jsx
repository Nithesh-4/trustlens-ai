import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import { TrendingUp, TrendingDown, ShieldCheck, Activity, ArrowRight, Wallet } from 'lucide-react';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

export default function DashboardPage({
  overview,
  portfolio,
  selectedSymbol,
  onSelectSymbol,
  onNavigate,
}) {
  const nifty = overview?.nifty50;
  const watchlist = overview?.watchlist || [];
  const recent = overview?.recent_analyses || [];

  const pulseChartData = {
    labels: watchlist.map((w) => w.symbol.replace('.NS', '')),
    datasets: [
      {
        label: 'Daily Change (%)',
        data: watchlist.map((w) => w.change_percent),
        backgroundColor: watchlist.map((w) =>
          w.change_percent >= 0 ? 'rgba(16, 185, 129, 0.78)' : 'rgba(244, 63, 94, 0.78)'
        ),
        borderRadius: 6,
      },
    ],
  };

  const pulseChartOpts = {
    indexAxis: 'y',
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y: { ticks: { color: '#e5e7eb', font: { weight: '600' } }, grid: { display: false } },
    },
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-4">
        <div className="card card-interactive" onClick={() => onNavigate('forecast')}>
          <div className="metric-label">NIFTY 50 (^NSEI)</div>
          <div className="metric-value">
            {nifty ? `₹${nifty.current_price.toLocaleString('en-IN')}` : '—'}
          </div>
          {nifty && (
            <div className={nifty.change >= 0 ? 'text-green' : 'text-red'} style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              {nifty.change >= 0 ? '+' : ''}
              {nifty.change} ({nifty.change_percent}%)
            </div>
          )}
          <div className="muted" style={{ fontSize: '0.74rem', marginTop: '6px' }}>
            {nifty?.freshness} • Click for Forecast
          </div>
        </div>

        <div className="card">
          <div className="metric-label">Active Research Desk</div>
          <div className="metric-value" style={{ fontSize: '1.3rem' }}>{selectedSymbol}</div>
          <div className="muted" style={{ fontSize: '0.82rem', marginTop: '4px' }}>
            4 LangGraph Agents Ready
          </div>
          <button
            className="btn btn-primary"
            style={{ marginTop: '10px', width: '100%', justifyContent: 'center' }}
            onClick={() => onNavigate('research')}
          >
            Inspect {selectedSymbol.replace('.NS', '')} <ArrowRight size={15} />
          </button>
        </div>

        <div className="card card-interactive" onClick={() => onNavigate('portfolio')}>
          <div className="metric-label">Paper Portfolio</div>
          <div className="metric-value">
            {portfolio ? `₹${portfolio.total_value_inr.toLocaleString('en-IN')}` : '—'}
          </div>
          {portfolio && (
            <div className={portfolio.total_pnl_inr >= 0 ? 'text-green' : 'text-red'} style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              P&amp;L: {portfolio.total_pnl_inr >= 0 ? '+' : ''}₹{portfolio.total_pnl_inr.toLocaleString('en-IN')} ({portfolio.total_pnl_pct}%)
            </div>
          )}
          <div className="muted" style={{ fontSize: '0.74rem', marginTop: '6px' }}>
            <Wallet size={12} style={{ verticalAlign: 'middle' }} /> {portfolio?.holdings?.length || 0} holdings • Manage
          </div>
        </div>

        <div className="card card-interactive" onClick={() => onNavigate('shock')}>
          <div className="metric-label">Shock Lab &amp; Guardrails</div>
          <div className="metric-value" style={{ fontSize: '1.25rem', color: 'var(--green)' }}>
            Active
          </div>
          <div className="muted" style={{ fontSize: '0.8rem', marginTop: '4px' }}>
            Test real shocks, rumours &amp; injections
          </div>
          <button className="btn" style={{ marginTop: '10px', width: '100%', justifyContent: 'center' }} onClick={() => onNavigate('shock')}>
            <ShieldCheck size={15} /> Open Shock Lab
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title"><Activity size={18} color="var(--accent)" /> Watchlist Momentum (%)</h3>
            <span className="muted" style={{ fontSize: '0.78rem' }}>Visual snapshot</span>
          </div>
          {watchlist.length > 0 ? <Bar data={pulseChartData} options={pulseChartOpts} /> : <p className="muted">Loading chart...</p>}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Quick Watchlist Switcher</h3>
            <span className="muted" style={{ fontSize: '0.78rem' }}>Pick a stock &amp; jump to a desk</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Price (₹)</th>
                  <th>Change</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {watchlist.map((w) => (
                  <tr
                    key={w.symbol}
                    style={{ background: w.symbol === selectedSymbol ? 'rgba(56,189,248,0.08)' : 'transparent' }}
                  >
                    <td>
                      <strong>{w.symbol.replace('.NS', '')}</strong>
                      <div className="muted" style={{ fontSize: '0.72rem' }}>{w.sector}</div>
                    </td>
                    <td>₹{w.current_price.toLocaleString('en-IN')}</td>
                    <td className={w.change >= 0 ? 'text-green' : 'text-red'}>
                      {w.change >= 0 ? <TrendingUp size={13} /> : <TrendingDown size={13} />}{' '}
                      {w.change_percent >= 0 ? '+' : ''}{w.change_percent}%
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '6px' }}>
                        <button
                          className="btn"
                          style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                          onClick={() => {
                            onSelectSymbol(w.symbol);
                            onNavigate('research');
                          }}
                        >
                          Chart
                        </button>
                        <button
                          className="btn btn-primary"
                          style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                          onClick={() => {
                            onSelectSymbol(w.symbol);
                            onNavigate('debate');
                          }}
                        >
                          Debate
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {recent.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Recent Research Runs</h3>
          </div>
          <div className="grid-3">
            {recent.slice(0, 6).map((r) => (
              <div
                key={r.run_id}
                className="card card-interactive"
                style={{ background: 'var(--bg)', padding: '12px' }}
                onClick={() => {
                  onSelectSymbol(r.symbol);
                  onNavigate('debate');
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <strong>{r.symbol}</strong>
                  <span className={`badge ${r.overall_stance === 'Constructive' ? 'badge-green' : r.overall_stance === 'Cautious' ? 'badge-red' : 'badge-amber'}`}>
                    {r.overall_stance}
                  </span>
                </div>
                <div className="muted" style={{ fontSize: '0.8rem', marginTop: '6px' }}>
                  4W Outperform Prob: <strong>{r.probability_outperform_pct}%</strong>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
