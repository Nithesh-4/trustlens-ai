import React, { useState } from 'react';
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
  LineController,
  BarController,
} from 'chart.js';
import { Chart } from 'react-chartjs-2';
import { RefreshCw, ExternalLink, ChevronDown, ChevronUp } from 'lucide-react';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  LineController,
  BarController,
  Title,
  Tooltip,
  Legend,
  Filler
);

export default function CompanyResearchPage({ research, loading, onRefresh }) {
  const [rangeDays, setRangeDays] = useState(90);
  const [showSma, setShowSma] = useState(true);
  const [newsFilter, setNewsFilter] = useState('all');
  const [expandedNewsId, setExpandedNewsId] = useState(null);

  if (loading) {
    return <div className="card">Loading verified market data, financials, and multi-agent research...</div>;
  }
  if (!research) {
    return <div className="card">Select a company to view research.</div>;
  }

  const { company, market_data, financials, news, technicals } = research;

  const slicedHistory = market_data.history.slice(-rangeDays);
  const priceLabels = slicedHistory.map((p) => p.date);
  const priceValues = slicedHistory.map((p) => p.close);
  const volumeValues = slicedHistory.map((p) => p.volume);

  // Compute rolling 20-day SMA for chart overlay
  const sma20Series = slicedHistory.map((_, idx) => {
    if (idx < 19) return null;
    const slice = slicedHistory.slice(idx - 19, idx + 1);
    const avg = slice.reduce((acc, item) => acc + item.close, 0) / 20;
    return Number(avg.toFixed(2));
  });

  const priceDatasets = [
    {
      type: 'line',
      label: `${company.symbol} Close (₹)`,
      data: priceValues,
      borderColor: '#38bdf8',
      backgroundColor: 'rgba(56, 189, 248, 0.12)',
      fill: true,
      tension: 0.25,
      pointRadius: 0,
      yAxisID: 'y',
      order: 1,
    },
    {
      type: 'bar',
      label: 'Volume',
      data: volumeValues,
      backgroundColor: 'rgba(129, 140, 248, 0.28)',
      borderRadius: 3,
      yAxisID: 'y1',
      order: 2,
    },
  ];
  if (showSma) {
    priceDatasets.push({
      type: 'line',
      label: '20-Day SMA (₹)',
      data: sma20Series,
      borderColor: '#f59e0b',
      borderDash: [5, 5],
      fill: false,
      tension: 0.25,
      pointRadius: 0,
      yAxisID: 'y',
      order: 0,
    });
  }

  const finPeriods = [...financials.periods].reverse();
  const finChartData = {
    labels: finPeriods.map((p) => p.period),
    datasets: [
      {
        type: 'bar',
        label: 'Revenue (₹ Cr)',
        data: finPeriods.map((p) => p.revenue_cr),
        backgroundColor: 'rgba(56, 189, 248, 0.72)',
        borderRadius: 6,
        yAxisID: 'y',
        order: 2,
      },
      {
        type: 'bar',
        label: 'Net Profit (₹ Cr)',
        data: finPeriods.map((p) => p.net_profit_cr),
        backgroundColor: 'rgba(16, 185, 129, 0.82)',
        borderRadius: 6,
        yAxisID: 'y',
        order: 1,
      },
      {
        type: 'line',
        label: 'Operating Margin (%)',
        data: finPeriods.map((p) => p.operating_margin_pct),
        borderColor: '#f59e0b',
        backgroundColor: '#f59e0b',
        tension: 0.25,
        pointRadius: 4,
        yAxisID: 'y1',
        order: 0,
      },
    ],
  };

  const priceChartOptions = {
    responsive: true,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#d1d5db' } } },
    scales: {
      x: { ticks: { color: '#9ca3af', maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y: { position: 'left', ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y1: { position: 'right', ticks: { color: '#818cf8' }, grid: { drawOnChartArea: false } },
    },
  };

  const finChartOptions = {
    responsive: true,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#d1d5db' } } },
    scales: {
      x: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y: { position: 'left', ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y1: { position: 'right', ticks: { color: '#f59e0b' }, grid: { drawOnChartArea: false } },
    },
  };

  const rsi = technicals.rsi_14 ?? 50;
  const rsiColor = rsi >= 70 ? 'var(--red)' : rsi <= 30 ? 'var(--green)' : 'var(--accent)';
  const sup = technicals.support_level || market_data.day_low;
  const res = technicals.resistance_level || market_data.day_high;
  const rangePct = res > sup ? Math.min(100, Math.max(0, ((market_data.current_price - sup) / (res - sup)) * 100)) : 50;

  const filteredNews = news.filter((n) => {
    if (newsFilter === 'official') return n.is_official;
    if (newsFilter === 'news') return !n.is_official;
    return true;
  });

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
              {company.exchange} • {company.sector} • {company.beginner_summary}
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span className="badge badge-blue">{market_data.freshness}</span>
            <button className="btn btn-primary" onClick={onRefresh}>
              <RefreshCw size={14} /> Rerun
            </button>
          </div>
        </div>

        <div className="grid-4" style={{ marginTop: '14px' }}>
          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">Latest Price</div>
            <div className="metric-value">₹{market_data.current_price.toLocaleString('en-IN')}</div>
            <div className={market_data.change >= 0 ? 'text-green' : 'text-red'} style={{ fontSize: '0.84rem' }}>
              {market_data.change >= 0 ? '+' : ''}{market_data.change} ({market_data.change_percent}%)
            </div>
          </div>

          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">RSI(14) Momentum Gauge</div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginTop: '4px' }}>
              <span className="metric-value" style={{ fontSize: '1.35rem', color: rsiColor }}>{rsi}</span>
              <span className="muted" style={{ fontSize: '0.75rem' }}>
                {rsi >= 70 ? 'Overbought' : rsi <= 30 ? 'Oversold' : 'Neutral'}
              </span>
            </div>
            <div className="meter-track" style={{ marginTop: '8px' }}>
              <div className="meter-fill" style={{ width: `${rsi}%`, background: rsiColor }} />
            </div>
          </div>

          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">20D Support → Resistance</div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginTop: '6px', fontWeight: 600 }}>
              <span>₹{sup.toLocaleString('en-IN')}</span>
              <span>₹{res.toLocaleString('en-IN')}</span>
            </div>
            <div className="meter-track" style={{ marginTop: '8px' }}>
              <div className="meter-fill" style={{ width: `${rangePct}%`, background: 'var(--accent-2)' }} />
            </div>
            <div className="muted" style={{ fontSize: '0.74rem', marginTop: '5px' }}>
              Trend: <strong>{technicals.trend}</strong>
            </div>
          </div>

          <div className="card" style={{ background: 'var(--bg)' }}>
            <div className="metric-label">MACD &amp; Volume</div>
            <div style={{ fontWeight: 700, fontSize: '1.1rem', marginTop: '6px' }}>
              MACD: {technicals.macd}
            </div>
            <div className="muted" style={{ fontSize: '0.76rem', marginTop: '4px' }}>
              Signal: {technicals.macd_signal} • Vol: {technicals.volume_ratio}x avg
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Price Action</h3>
            <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
              <div className="pill-group">
                {[30, 60, 90].map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`pill-btn ${rangeDays === d ? 'active' : ''}`}
                    onClick={() => setRangeDays(d)}
                  >
                    {d}D
                  </button>
                ))}
              </div>
              <button
                type="button"
                className={`btn ${showSma ? 'btn-primary' : ''}`}
                style={{ padding: '5px 10px', fontSize: '0.76rem' }}
                onClick={() => setShowSma(!showSma)}
              >
                20-DMA
              </button>
            </div>
          </div>
          <Chart type="bar" data={{ labels: priceLabels, datasets: priceDatasets }} options={priceChartOptions} />
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Quarterly Revenue, Profit (Bar) &amp; Margin % (Line)</h3>
          </div>
          <Chart type="bar" data={finChartData} options={finChartOptions} />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Announcements &amp; News ({filteredNews.length})</h3>
          <div className="pill-group">
            {[
              { id: 'all', label: 'All' },
              { id: 'official', label: 'Official Filings' },
              { id: 'news', label: 'Market News' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`pill-btn ${newsFilter === tab.id ? 'active' : ''}`}
                onClick={() => setNewsFilter(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {filteredNews.map((n) => {
            const isOpen = expandedNewsId === n.id;
            return (
              <div key={n.id} style={{ padding: '12px', background: 'var(--bg)', borderRadius: '8px', border: '1px solid var(--border)' }}>
                <button
                  type="button"
                  className="accordion-header"
                  onClick={() => setExpandedNewsId(isOpen ? null : n.id)}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                    <span className={`badge ${n.is_official ? 'badge-green' : 'badge-blue'}`}>{n.source_name}</span>
                    <strong style={{ fontSize: '0.9rem' }}>{n.title}</strong>
                  </div>
                  {isOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
                {isOpen && (
                  <div style={{ marginTop: '10px', paddingTop: '8px', borderTop: '1px solid var(--border)' }}>
                    <p className="muted" style={{ margin: '0 0 8px', fontSize: '0.85rem' }}>{n.summary}</p>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem' }} className="muted">
                      <span>Published: {n.published_at.slice(0, 10)}</span>
                      <a href={n.source_url} target="_blank" rel="noreferrer">
                        Open Source <ExternalLink size={12} />
                      </a>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
