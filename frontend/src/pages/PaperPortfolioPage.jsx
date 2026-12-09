import React, { useState, useEffect } from 'react';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';
import { Doughnut } from 'react-chartjs-2';
import { Wallet, ShieldAlert, CheckCircle2 } from 'lucide-react';
import { POPULAR_SYMBOLS } from '../constants';

ChartJS.register(ArcElement, Tooltip, Legend);

export default function PaperPortfolioPage({ portfolio, selectedSymbol, onTrade, onUpdateLimits }) {
  const [symbol, setSymbol] = useState(selectedSymbol || 'RELIANCE.NS');
  const [action, setAction] = useState('BUY');
  const [amount, setAmount] = useState('50000');
  const [feedback, setFeedback] = useState(null);

  const [limits, setLimits] = useState({
    max_company_allocation_pct: 10,
    max_sector_allocation_pct: 30,
    max_drawdown_pct: 10,
  });

  useEffect(() => {
    if (portfolio?.risk_limits) {
      setLimits(portfolio.risk_limits);
    }
  }, [portfolio]);

  useEffect(() => {
    if (selectedSymbol) setSymbol(selectedSymbol);
  }, [selectedSymbol]);

  if (!portfolio) return <div className="card">Loading simulated paper portfolio...</div>;

  const handleTradeSubmit = async (e) => {
    e.preventDefault();
    setFeedback(null);
    const res = await onTrade({
      symbol,
      action,
      allocation_amount_inr: parseFloat(amount) || 0,
    });
    setFeedback(res);
  };

  const handleLimitsSubmit = async (e) => {
    e.preventDefault();
    await onUpdateLimits({
      max_company_allocation_pct: parseFloat(limits.max_company_allocation_pct),
      max_sector_allocation_pct: parseFloat(limits.max_sector_allocation_pct),
      max_drawdown_pct: parseFloat(limits.max_drawdown_pct),
    });
    setFeedback({ accepted: true, message: 'Risk limits updated.' });
  };

  const sectorLabels = Object.keys(portfolio.sector_exposure || {});
  const sectorValues = Object.values(portfolio.sector_exposure || {});
  const sectorChart = {
    labels: sectorLabels.length ? sectorLabels : ['Cash (100%)'],
    datasets: [
      {
        data: sectorValues.length ? sectorValues : [100],
        backgroundColor: ['#38bdf8', '#818cf8', '#10b981', '#f59e0b', '#f43f5e', '#a855f7'],
        borderWidth: 0,
      },
    ],
  };

  const investedPct = portfolio.total_value_inr > 0
    ? ((portfolio.invested_value_inr / portfolio.total_value_inr) * 100).toFixed(1)
    : '0.0';
  const topHoldingPct = portfolio.holdings.length > 0
    ? Math.max(...portfolio.holdings.map((h) => h.allocation_pct)).toFixed(1)
    : '0.0';

  const handleQuickResearchAlloc = async () => {
    setFeedback(null);
    const fivePct = Math.round(portfolio.total_value_inr * 0.05);
    const res = await onTrade({
      symbol,
      action: 'BUY',
      allocation_amount_inr: fivePct,
      note: `Research-driven 5% simulated allocation into ${symbol}`,
    });
    setFeedback(res);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-4">
        <div className="card">
          <div className="metric-label">Total Portfolio Value</div>
          <div className="metric-value">₹{portfolio.total_value_inr.toLocaleString('en-IN')}</div>
          <div className="muted" style={{ fontSize: '0.76rem' }}>
            Invested: {investedPct}% • Holdings: {portfolio.holdings.length} • Max Pos: {topHoldingPct}%
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Available Cash</div>
          <div className="metric-value">₹{portfolio.cash_inr.toLocaleString('en-IN')}</div>
        </div>
        <div className="card">
          <div className="metric-label">Total P&amp;L</div>
          <div className={`metric-value ${portfolio.total_pnl_inr >= 0 ? 'text-green' : 'text-red'}`}>
            {portfolio.total_pnl_inr >= 0 ? '+' : ''}₹{portfolio.total_pnl_inr.toLocaleString('en-IN')}
          </div>
          <div className="muted" style={{ fontSize: '0.78rem' }}>{portfolio.total_pnl_pct}%</div>
        </div>
        <div className="card">
          <div className="metric-label">Current Drawdown</div>
          <div className="metric-value" style={{ color: portfolio.current_drawdown_pct > portfolio.risk_limits.max_drawdown_pct ? 'var(--red)' : 'var(--green)' }}>
            {portfolio.current_drawdown_pct}%
          </div>
          <div className="muted" style={{ fontSize: '0.78rem' }}>Limit: {portfolio.risk_limits.max_drawdown_pct}%</div>
        </div>
      </div>

      {portfolio.risk_alerts.length > 0 && (
        <div className="danger-banner">
          <ShieldAlert size={15} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
          <strong>Active Risk Alerts:</strong> {portfolio.risk_alerts.join(' | ')}
        </div>
      )}

      {feedback && (
        <div className={feedback.accepted ? 'success-banner' : 'danger-banner'}>
          {feedback.accepted ? <CheckCircle2 size={15} style={{ verticalAlign: 'middle', marginRight: '6px' }} /> : <ShieldAlert size={15} style={{ verticalAlign: 'middle', marginRight: '6px' }} />}
          <strong>{feedback.accepted ? 'Order Executed:' : 'Risk Guardrail Blocked:'}</strong> {feedback.message}
        </div>
      )}

      <div className="grid-3">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: '12px' }}><Wallet size={17} /> Simulated Trade</h3>
          <form onSubmit={handleTradeSubmit}>
            <div className="form-group">
              <label>Company Symbol</label>
              <select value={symbol} onChange={(e) => setSymbol(e.target.value)}>
                {POPULAR_SYMBOLS.map((s) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Action</label>
              <select value={action} onChange={(e) => setAction(e.target.value)}>
                <option value="BUY">BUY (Simulated)</option>
                <option value="SELL">SELL (Simulated)</option>
              </select>
            </div>
            <div className="form-group">
              <label>Allocation Amount (₹ INR)</label>
              <input
                className="input-field"
                type="number"
                min="1000"
                step="1000"
                value={amount}
                onChange={(e) => setAmount(e.target.value)}
              />
              <div className="muted" style={{ fontSize: '0.74rem', marginTop: '4px' }}>
                Tip: Try ₹2,50,000 to test the 10% company risk-limit blocker.
              </div>
            </div>
            <button type="submit" className="btn btn-primary" style={{ width: '100%', justifyContent: 'center' }}>
              Submit Simulated Order
            </button>
            <button type="button" className="btn" style={{ width: '100%', justifyContent: 'center', marginTop: '8px' }} onClick={handleQuickResearchAlloc}>
              Simulate 5% Research Allocation ({symbol})
            </button>
          </form>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: '12px' }}>Configurable Risk Limits</h3>
          <form onSubmit={handleLimitsSubmit}>
            <div className="form-group">
              <label>Max Allocation per Company (%)</label>
              <input
                className="input-field"
                type="number"
                min="1"
                max="100"
                value={limits.max_company_allocation_pct}
                onChange={(e) => setLimits({ ...limits, max_company_allocation_pct: e.target.value })}
              />
            </div>
            <div className="form-group">
              <label>Max Allocation per Sector (%)</label>
              <input
                className="input-field"
                type="number"
                min="1"
                max="100"
                value={limits.max_sector_allocation_pct}
                onChange={(e) => setLimits({ ...limits, max_sector_allocation_pct: e.target.value })}
              />
            </div>
            <div className="form-group">
              <label>Max Portfolio Drawdown (%)</label>
              <input
                className="input-field"
                type="number"
                min="1"
                max="100"
                value={limits.max_drawdown_pct}
                onChange={(e) => setLimits({ ...limits, max_drawdown_pct: e.target.value })}
              />
            </div>
            <button type="submit" className="btn" style={{ width: '100%', justifyContent: 'center' }}>
              Save Risk Controls
            </button>
          </form>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: '12px' }}>Sector Exposure</h3>
          <div style={{ maxWidth: '240px', margin: '0 auto' }}>
            <Doughnut data={sectorChart} options={{ plugins: { legend: { position: 'bottom', labels: { color: '#d1d5db' } } } }} />
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title" style={{ marginBottom: '12px' }}>Simulated Holdings</h3>
        {portfolio.holdings.length === 0 ? (
          <p className="muted">No holdings yet. Use the Simulated Trade panel above to allocate capital.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Sector</th>
                  <th>Shares</th>
                  <th>Avg Price</th>
                  <th>Current Price</th>
                  <th>Market Value</th>
                  <th>Allocation</th>
                  <th>P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {portfolio.holdings.map((h) => (
                  <tr key={h.symbol}>
                    <td><strong>{h.symbol}</strong></td>
                    <td className="muted">{h.sector}</td>
                    <td>{h.shares}</td>
                    <td>₹{h.avg_price.toLocaleString('en-IN')}</td>
                    <td>₹{h.current_price.toLocaleString('en-IN')}</td>
                    <td>₹{h.market_value.toLocaleString('en-IN')}</td>
                    <td>{h.allocation_pct}%</td>
                    <td className={h.pnl_inr >= 0 ? 'text-green' : 'text-red'}>
                      {h.pnl_inr >= 0 ? '+' : ''}₹{h.pnl_inr.toLocaleString('en-IN')} ({h.pnl_pct}%)
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <h3 className="card-title" style={{ marginBottom: '12px' }}>Simulated Transaction &amp; Guardrail Log</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Symbol</th>
                <th>Action</th>
                <th>Amount (₹)</th>
                <th>Status</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody>
              {portfolio.transactions.map((t) => (
                <tr key={t.tx_id}>
                  <td><code>{t.tx_id}</code></td>
                  <td><strong>{t.symbol}</strong></td>
                  <td>{t.action}</td>
                  <td>₹{t.amount_inr.toLocaleString('en-IN')}</td>
                  <td>
                    <span className={`badge ${t.status === 'executed' ? 'badge-green' : 'badge-red'}`}>
                      {t.status}
                    </span>
                  </td>
                  <td className="muted" style={{ fontSize: '0.82rem' }}>{t.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
