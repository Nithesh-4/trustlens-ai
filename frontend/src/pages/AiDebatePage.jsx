import React, { useState } from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import { TrendingUp, TrendingDown, BarChart2, Scale, ExternalLink, X } from 'lucide-react';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

export default function AiDebatePage({ research, loading }) {
  const [judgeTab, setJudgeTab] = useState('stronger');
  const [selectedAgent, setSelectedAgent] = useState('all');
  const [inspectedClaim, setInspectedClaim] = useState(null);

  if (loading) return <div className="card">Running LangGraph Multi-Agent Debate...</div>;
  if (!research) return <div className="card">Select a company first.</div>;

  const { agents, judge, evidence } = research;
  const evidenceMap = Object.fromEntries((evidence || []).map((e) => [e.claim_id, e]));

  const confChartData = {
    labels: agents.map((a) => a.agent_name.replace(' Analyst', '')),
    datasets: [
      {
        label: 'Agent Confidence (%)',
        data: agents.map((a) => Math.round(a.confidence * 100)),
        backgroundColor: ['rgba(16, 185, 129, 0.8)', 'rgba(244, 63, 94, 0.8)', 'rgba(56, 189, 248, 0.8)'],
        borderRadius: 6,
      },
    ],
  };

  const confChartOpts = {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      y: { min: 0, max: 100, ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      x: { ticks: { color: '#e5e7eb', font: { weight: '600' } }, grid: { display: false } },
    },
  };

  const badgeForAgent = (name) => {
    if (name.includes('Bullish')) return { cls: 'badge-green', icon: <TrendingUp size={15} /> };
    if (name.includes('Bearish')) return { cls: 'badge-red', icon: <TrendingDown size={15} /> };
    return { cls: 'badge-blue', icon: <BarChart2 size={15} /> };
  };

  const visibleAgents =
    selectedAgent === 'all'
      ? agents
      : agents.filter((a) => a.agent_name.toLowerCase().includes(selectedAgent));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-2">
        <div className="card" style={{ borderColor: 'rgba(129, 140, 248, 0.45)' }}>
          <div className="card-header">
            <h2 className="card-title" style={{ fontSize: '1.15rem' }}>
              <Scale size={19} color="var(--accent-2)" /> Judge Agent Verdict
            </h2>
            <span className={`badge ${judge.overall_stance === 'Constructive' ? 'badge-green' : judge.overall_stance === 'Cautious' ? 'badge-red' : 'badge-amber'}`}>
              {judge.overall_stance}
            </span>
          </div>
          <p style={{ fontSize: '0.93rem', margin: '0 0 12px' }}>{judge.conclusion}</p>
          <div style={{ background: 'rgba(56,189,248,0.08)', padding: '10px 12px', borderRadius: '8px', fontSize: '0.84rem', marginBottom: '14px' }}>
            <strong>Beginner Takeaway:</strong> {judge.beginner_summary}
          </div>

          <div className="pill-group" style={{ marginBottom: '12px', flexWrap: 'wrap' }}>
            {[
              { id: 'stronger', label: 'Stronger Evidence' },
              { id: 'uncertain', label: 'Uncertain' },
              { id: 'risks', label: 'Risks & Rejected' },
              { id: 'facts', label: 'Facts vs AI' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                className={`pill-btn ${judgeTab === t.id ? 'active' : ''}`}
                onClick={() => setJudgeTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          {judgeTab === 'stronger' && (
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.stronger_arguments.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          )}
          {judgeTab === 'uncertain' && (
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.uncertain_arguments.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          )}
          {judgeTab === 'risks' && (
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.key_risks.map((r, i) => <li key={i}>{r}</li>)}
              {judge.rejected_claims.map((rc, i) => (
                <li key={`rej-${i}`} className="text-red"><strong>Rejected:</strong> {rc}</li>
              ))}
            </ul>
          )}
          {judgeTab === 'facts' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {Object.entries(judge.facts_vs_interpretations || {}).map(([bucket, items]) => (
                <div key={bucket} style={{ background: 'var(--bg)', padding: '8px 10px', borderRadius: '6px' }}>
                  <strong style={{ fontSize: '0.8rem', color: 'var(--accent)' }}>{bucket}</strong>
                  <ul className="list-clean" style={{ fontSize: '0.8rem', marginTop: '4px' }}>
                    {items.map((item, i) => <li key={i}>{item}</li>)}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Agent Conviction Comparison</h3>
            <span className="badge badge-blue">{judge.execution_mode}</span>
          </div>
          <Bar data={confChartData} options={confChartOpts} />
          <div className="muted" style={{ fontSize: '0.8rem', marginTop: '12px' }}>
            Click any <strong>Claim ID</strong> chip on an analyst card below to inspect its verified source passage inline.
          </div>
        </div>
      </div>

      {inspectedClaim && (
        <div className="card" style={{ borderColor: 'var(--accent)', background: 'rgba(56,189,248,0.06)' }}>
          <div className="card-header">
            <h3 className="card-title">
              Inline Citation Inspector: <code>{inspectedClaim.claim_id}</code>
            </h3>
            <button type="button" className="btn" style={{ padding: '4px 8px' }} onClick={() => setInspectedClaim(null)}>
              <X size={14} /> Close
            </button>
          </div>
          <p style={{ margin: '0 0 6px', fontWeight: 600 }}>{inspectedClaim.claim}</p>
          <p className="muted" style={{ margin: '0 0 8px', fontSize: '0.85rem' }}>
            “{inspectedClaim.supporting_passage}”
          </p>
          <div style={{ display: 'flex', gap: '12px', alignItems: 'center', fontSize: '0.8rem' }}>
            <span className="badge badge-green">{inspectedClaim.verification_status}</span>
            <span>Source: <strong>{inspectedClaim.source_name}</strong> ({inspectedClaim.publication_date})</span>
            <a href={inspectedClaim.source_url} target="_blank" rel="noreferrer">
              Open Source <ExternalLink size={12} />
            </a>
          </div>
        </div>
      )}

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
        <h3 style={{ margin: 0 }}>Analyst Perspectives</h3>
        <div className="pill-group">
          {[
            { id: 'all', label: 'All 3 Analysts' },
            { id: 'bullish', label: 'Bullish' },
            { id: 'bearish', label: 'Bearish' },
            { id: 'technical', label: 'Technical' },
          ].map((f) => (
            <button
              key={f.id}
              type="button"
              className={`pill-btn ${selectedAgent === f.id ? 'active' : ''}`}
              onClick={() => setSelectedAgent(f.id)}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid-3">
        {visibleAgents.map((ag) => {
          const b = badgeForAgent(ag.agent_name);
          return (
            <div key={ag.agent_name} className="card">
              <div className="card-header">
                <h3 className="card-title">{b.icon} {ag.agent_name}</h3>
                <span className={`badge ${b.cls}`}>{Math.round(ag.confidence * 100)}%</span>
              </div>
              <div className="meter-track" style={{ marginBottom: '10px' }}>
                <div
                  className="meter-fill"
                  style={{
                    width: `${Math.round(ag.confidence * 100)}%`,
                    background: ag.agent_name.includes('Bullish') ? 'var(--green)' : ag.agent_name.includes('Bearish') ? 'var(--red)' : 'var(--accent)',
                  }}
                />
              </div>
              <p style={{ fontSize: '0.88rem', margin: '0 0 10px' }}>{ag.summary}</p>
              <ul className="list-clean" style={{ fontSize: '0.82rem', marginBottom: '12px' }}>
                {ag.key_points.map((pt, idx) => <li key={idx}>{pt}</li>)}
              </ul>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '5px' }}>
                {ag.cited_claim_ids.map((cid) => (
                  <button
                    key={cid}
                    type="button"
                    className="badge badge-blue chip-clickable"
                    onClick={() => evidenceMap[cid] && setInspectedClaim(evidenceMap[cid])}
                  >
                    {cid}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
