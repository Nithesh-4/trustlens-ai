import React from 'react';
import { TrendingUp, TrendingDown, BarChart2, Scale, AlertTriangle } from 'lucide-react';

export default function AiDebatePage({ research, loading }) {
  if (loading) return <div className="card">Running LangGraph Multi-Agent Debate...</div>;
  if (!research) return <div className="card">Select a company first.</div>;

  const { agents, judge } = research;

  const badgeForAgent = (name) => {
    if (name.includes('Bullish')) return { cls: 'badge-green', icon: <TrendingUp size={15} /> };
    if (name.includes('Bearish')) return { cls: 'badge-red', icon: <TrendingDown size={15} /> };
    return { cls: 'badge-blue', icon: <BarChart2 size={15} /> };
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="card" style={{ borderColor: 'rgba(129, 140, 248, 0.45)' }}>
        <div className="card-header">
          <h2 className="card-title" style={{ fontSize: '1.2rem' }}>
            <Scale size={20} color="var(--accent-2)" /> Judge Agent Final Thesis
          </h2>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
            <span className={`badge ${judge.overall_stance === 'Constructive' ? 'badge-green' : judge.overall_stance === 'Cautious' ? 'badge-red' : 'badge-amber'}`}>
              {judge.overall_stance}
            </span>
            <span className="badge badge-blue">{judge.execution_mode}</span>
          </div>
        </div>

        <p style={{ fontSize: '0.96rem', margin: '6px 0 12px' }}>{judge.conclusion}</p>
        <p className="muted" style={{ fontSize: '0.86rem', margin: '0 0 12px' }}>
          <strong>Reasoning:</strong> {judge.reasoning}
        </p>

        <div style={{ background: 'rgba(56,189,248,0.08)', padding: '10px 14px', borderRadius: '8px', fontSize: '0.86rem', marginBottom: '14px' }}>
          <strong>Beginner Takeaway:</strong> {judge.beginner_summary}
        </div>

        <div className="grid-3">
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--green)' }}>Stronger Evidence</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.stronger_arguments.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          </div>
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--amber)' }}>Uncertain / Open Questions</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.uncertain_arguments.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          </div>
          <div>
            <h4 style={{ margin: '0 0 8px', color: 'var(--red)' }}>Key Risks &amp; Rejected Claims</h4>
            <ul className="list-clean" style={{ fontSize: '0.84rem' }}>
              {judge.key_risks.map((r, i) => <li key={i}>{r}</li>)}
              {judge.rejected_claims.map((rc, i) => (
                <li key={`rej-${i}`} className="text-red"><strong>Rejected/Unverified:</strong> {rc}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      <div className="grid-3">
        {agents.map((ag) => {
          const b = badgeForAgent(ag.agent_name);
          return (
            <div key={ag.agent_name} className="card">
              <div className="card-header">
                <h3 className="card-title">{b.icon} {ag.agent_name}</h3>
                <span className={`badge ${b.cls}`}>{Math.round(ag.confidence * 100)}% conf</span>
              </div>
              <div className="muted" style={{ fontSize: '0.8rem', marginBottom: '8px' }}>{ag.stance}</div>
              <p style={{ fontSize: '0.88rem', margin: '0 0 10px' }}>{ag.summary}</p>
              <ul className="list-clean" style={{ fontSize: '0.83rem', marginBottom: '12px' }}>
                {ag.key_points.map((pt, idx) => <li key={idx}>{pt}</li>)}
              </ul>
              <div style={{ fontSize: '0.78rem', padding: '8px', background: 'var(--bg)', borderRadius: '6px', marginBottom: '8px' }}>
                <strong>Simple Explanation:</strong> {ag.beginner_explanation}
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', marginBottom: '8px' }}>
                {ag.cited_claim_ids.map((cid) => (
                  <span key={cid} className="badge badge-blue">{cid}</span>
                ))}
              </div>
              <div className="muted" style={{ fontSize: '0.75rem' }}>
                <AlertTriangle size={12} style={{ verticalAlign: 'middle' }} /> {ag.uncertainty_notes}
              </div>
            </div>
          );
        })}
      </div>

      <div className="card">
        <h3 className="card-title" style={{ marginBottom: '12px' }}>Explainability: Facts vs. Calculations vs. AI Interpretations</h3>
        <div className="grid-3">
          {Object.entries(judge.facts_vs_interpretations || {}).map(([bucket, items]) => (
            <div key={bucket} style={{ background: 'var(--bg)', padding: '12px', borderRadius: '8px' }}>
              <h4 style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--accent)' }}>{bucket}</h4>
              <ul className="list-clean" style={{ fontSize: '0.82rem' }}>
                {items.map((item, i) => <li key={i}>{item}</li>)}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
