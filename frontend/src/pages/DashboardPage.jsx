import React from 'react';
import { TrendingUp, TrendingDown, ShieldCheck, Activity, ArrowRight, Wallet } from 'lucide-react';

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

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-4">
        <div className="card">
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
            {nifty?.provider} • {nifty?.freshness}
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
            Open Company Research <ArrowRight size={15} />
          </button>
        </div>

        <div className="card">
          <div className="metric-label">Paper Portfolio Value</div>
          <div className="metric-value">
            {portfolio ? `₹${portfolio.total_value_inr.toLocaleString('en-IN')}` : '—'}
          </div>
          {portfolio && (
            <div className={portfolio.total_pnl_inr >= 0 ? 'text-green' : 'text-red'} style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              P&amp;L: {portfolio.total_pnl_inr >= 0 ? '+' : ''}₹{portfolio.total_pnl_inr.toLocaleString('en-IN')} ({portfolio.total_pnl_pct}%)
            </div>
          )}
          <button className="btn" style={{ marginTop: '10px', width: '100%', justifyContent: 'center' }} onClick={() => onNavigate('portfolio')}>
            <Wallet size={15} /> Manage Paper Portfolio
          </button>
        </div>

        <div className="card">
          <div className="metric-label">Shock Lab &amp; Guardrails</div>
          <div className="metric-value" style={{ fontSize: '1.25rem', color: 'var(--green)' }}>
            Active
          </div>
          <div className="muted" style={{ fontSize: '0.8rem', marginTop: '4px' }}>
            Prompt-injection &amp; rumour cross-check enabled
          </div>
          <button className="btn" style={{ marginTop: '10px', width: '100%', justifyContent: 'center' }} onClick={() => onNavigate('shock')}>
            <ShieldCheck size={15} /> Launch Shock Lab
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title"><Activity size={18} color="var(--accent)" /> NSE Watchlist</h3>
            <span className="muted" style={{ fontSize: '0.78rem' }}>Click any stock to research</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Company</th>
                  <th>Price (₹)</th>
                  <th>Change</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {watchlist.map((w) => (
                  <tr
                    key={w.symbol}
                    style={{ cursor: 'pointer', background: w.symbol === selectedSymbol ? 'rgba(56,189,248,0.07)' : 'transparent' }}
                    onClick={() => {
                      onSelectSymbol(w.symbol);
                      onNavigate('research');
                    }}
                  >
                    <td><strong>{w.symbol}</strong></td>
                    <td className="muted">{w.name}</td>
                    <td>₹{w.current_price.toLocaleString('en-IN')}</td>
                    <td className={w.change >= 0 ? 'text-green' : 'text-red'}>
                      {w.change >= 0 ? <TrendingUp size={13} /> : <TrendingDown size={13} />}{' '}
                      {w.change_percent >= 0 ? '+' : ''}{w.change_percent}%
                    </td>
                    <td><span className="badge badge-blue">{w.freshness}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Recently Analysed Companies</h3>
          </div>
          {recent.length === 0 ? (
            <p className="muted">No research runs yet. Select a company from the watchlist or search bar to begin.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th>Judge Stance</th>
                    <th>4W Outperform Prob</th>
                    <th>Trigger</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((r) => (
                    <tr
                      key={r.run_id}
                      style={{ cursor: 'pointer' }}
                      onClick={() => {
                        onSelectSymbol(r.symbol);
                        onNavigate('debate');
                      }}
                    >
                      <td><strong>{r.symbol}</strong></td>
                      <td>
                        <span className={`badge ${r.overall_stance === 'Constructive' ? 'badge-green' : r.overall_stance === 'Cautious' ? 'badge-red' : 'badge-amber'}`}>
                          {r.overall_stance}
                        </span>
                      </td>
                      <td>{r.probability_outperform_pct}%</td>
                      <td className="muted" style={{ fontSize: '0.78rem' }}>{r.trigger_type}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
