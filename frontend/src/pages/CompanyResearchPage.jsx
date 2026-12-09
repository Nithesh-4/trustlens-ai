import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  Filler,
} from 'chart.js';
import { Line, Bar } from 'react-chartjs-2';
import { RefreshCw, ExternalLink, BookOpen } from 'lucide-react';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

export default function CompanyResearchPage({ research, loading, onRefresh }) {
  if (loading) {
    return <div className="card">Loading verified market data, financials, and multi-agent research...</div>;
  }
  if (!research) {
    return <div className="card">Select a company to view research.</div>;
  }

  const { company, market_data, financials, news, technicals } = research;

  const priceLabels = market_data.history.map((p) => p.date);
  const priceValues = market_data.history.map((p) => p.close);

  const priceChartData = {
    labels: priceLabels,
    datasets: [
      {
        label: `${company.symbol} Close (₹)`,
        data: priceValues,
        borderColor: '#38bdf8',
        backgroundColor: 'rgba(56, 189, 248, 0.12)',
        fill: true,
        tension: 0.25,
        pointRadius: 0,
      },
    ],
  };

  const finPeriods = [...financials.periods].reverse();
  const finChartData = {
    labels: finPeriods.map((p) => p.period),
    datasets: [
      {
        label: 'Revenue (₹ Cr)',
        data: finPeriods.map((p) => p.revenue_cr),
        backgroundColor: 'rgba(56, 189, 248, 0.7)',
      },
      {
        label: 'Net Profit (₹ Cr)',
        data: finPeriods.map((p) => p.net_profit_cr),
        backgroundColor: 'rgba(16, 185, 129, 0.8)',
      },
    ],
  };

  const chartOptions = {
    responsive: true,
    plugins: { legend: { labels: { color: '#d1d5db' } } },
    scales: {
      x: { ticks: { color: '#9ca3af', maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
    },
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      {market_data.warning && (
        <div className="warning-banner">
          <strong>Data Freshness Notice:</strong> {market_data.warning}
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <h2 style={{ margin: 0, fontSize: '1.35rem' }}>
              {company.name} <span className="muted">({company.symbol})</span>
            </h2>
            <div className="muted" style={{ fontSize: '0.84rem', marginTop: '4px' }}>
              {company.exchange} • {company.sector} • {company.industry}
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span className="badge badge-blue">{market_data.provider} ({market_data.freshness})</span>
            <button className="btn btn-primary" onClick={onRefresh}>
              <RefreshCw size={14} /> Rerun Research
            </button>
          </div>
        </div>

        <p style={{ margin: '8px 0 12px', fontSize: '0.92rem' }}>{company.description}</p>
        <div style={{ background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.25)', padding: '10px 14px', borderRadius: '8px', fontSize: '0.86rem' }}>
          <BookOpen size={14} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
          <strong>Beginner Plain-English Summary:</strong> {company.beginner_summary}
        </div>

        <div className="grid-4" style={{ marginTop: '16px' }}>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Latest Price</div>
            <div className="metric-value">₹{market_data.current_price.toLocaleString('en-IN')}</div>
            <div className={market_data.change >= 0 ? 'text-green' : 'text-red'} style={{ fontSize: '0.84rem' }}>
              {market_data.change >= 0 ? '+' : ''}{market_data.change} ({market_data.change_percent}%)
            </div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Day Range</div>
            <div style={{ fontWeight: 600, marginTop: '6px' }}>
              ₹{market_data.day_low.toLocaleString('en-IN')} – ₹{market_data.day_high.toLocaleString('en-IN')}
            </div>
            <div className="muted" style={{ fontSize: '0.78rem', marginTop: '4px' }}>
              Prev Close: ₹{market_data.previous_close.toLocaleString('en-IN')}
            </div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Technical Trend</div>
            <div style={{ fontWeight: 700, fontSize: '1.1rem', marginTop: '6px' }}>{technicals.trend}</div>
            <div className="muted" style={{ fontSize: '0.78rem', marginTop: '4px' }}>
              RSI(14): {technicals.rsi_14} • 20-DMA: ₹{technicals.sma_20}
            </div>
          </div>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Timestamp</div>
            <div style={{ fontSize: '0.82rem', marginTop: '6px', fontWeight: 600 }}>
              {new Date(market_data.timestamp).toLocaleString()}
            </div>
            <div className="muted" style={{ fontSize: '0.75rem', marginTop: '4px' }}>
              Vol: {market_data.volume.toLocaleString('en-IN')}
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Historical Price Movement (90 Days)</h3>
          </div>
          <Line data={priceChartData} options={chartOptions} />
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Quarterly Revenue &amp; Net Profit (₹ Cr)</h3>
          </div>
          <Bar data={finChartData} options={chartOptions} />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Company Announcements &amp; Financial News</h3>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          {news.map((n) => (
            <div key={n.id} style={{ padding: '12px', background: 'var(--bg)', borderRadius: '8px', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <strong>{n.title}</strong>
                <span className={`badge ${n.is_official ? 'badge-green' : 'badge-blue'}`}>
                  {n.source_name}
                </span>
              </div>
              <p className="muted" style={{ margin: '6px 0', fontSize: '0.85rem' }}>{n.summary}</p>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem' }} className="muted">
                <span>Published: {n.published_at.slice(0, 10)}</span>
                <a href={n.source_url} target="_blank" rel="noreferrer">
                  View Source <ExternalLink size={12} />
                </a>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
