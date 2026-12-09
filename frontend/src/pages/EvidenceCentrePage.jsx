import React, { useState } from 'react';
import { ShieldCheck, ExternalLink, CheckCircle2, AlertTriangle, XCircle, ChevronDown, ChevronUp } from 'lucide-react';

export default function EvidenceCentrePage({ research, securityEvents }) {
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [expandedId, setExpandedId] = useState(null);

  if (!research) return <div className="card">Select a company to inspect evidence.</div>;

  const evidence = research.evidence || [];
  const verifiedCount = evidence.filter((e) => e.verification_status === 'verified').length;
  const unverifiedCount = evidence.filter((e) => e.verification_status === 'unverified').length;
  const conflictingCount = evidence.filter((e) => e.verification_status === 'conflicting').length;

  const filtered = evidence.filter((e) => {
    const matchesStatus = filter === 'all' || e.verification_status === filter;
    const q = query.trim().toLowerCase();
    const matchesQuery =
      !q ||
      e.claim_id.toLowerCase().includes(q) ||
      e.claim.toLowerCase().includes(q) ||
      e.source_name.toLowerCase().includes(q);
    return matchesStatus && matchesQuery;
  });

  const statusBadge = (status) => {
    if (status === 'verified') return <span className="badge badge-green"><CheckCircle2 size={13} /> Verified</span>;
    if (status === 'conflicting') return <span className="badge badge-red"><XCircle size={13} /> Conflicting</span>;
    return <span className="badge badge-amber"><AlertTriangle size={13} /> Unverified</span>;
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="grid-3">
        <div className="card card-interactive" onClick={() => setFilter('verified')}>
          <div className="metric-label">Verified Claims</div>
          <div className="metric-value text-green">{verifiedCount}</div>
        </div>
        <div className="card card-interactive" onClick={() => setFilter('unverified')}>
          <div className="metric-label">Unverified Claims</div>
          <div className="metric-value" style={{ color: 'var(--amber)' }}>{unverifiedCount}</div>
        </div>
        <div className="card card-interactive" onClick={() => setFilter('conflicting')}>
          <div className="metric-label">Conflicting Claims</div>
          <div className="metric-value text-red">{conflictingCount}</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <h2 className="card-title" style={{ fontSize: '1.15rem' }}>
            <ShieldCheck size={19} color="var(--green)" /> Evidence &amp; Citation Explorer ({filtered.length})
          </h2>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            <input
              className="input-field"
              style={{ width: '220px', padding: '6px 10px' }}
              placeholder="Filter by Claim ID or keyword..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="pill-group">
              {['all', 'verified', 'unverified', 'conflicting'].map((f) => (
                <button
                  key={f}
                  type="button"
                  className={`pill-btn ${filter === f ? 'active' : ''}`}
                  onClick={() => setFilter(f)}
                >
                  {f.charAt(0).toUpperCase() + f.slice(1)}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {filtered.map((ev) => {
            const isOpen = expandedId === ev.claim_id;
            return (
              <div key={ev.claim_id} style={{ padding: '12px', background: 'var(--bg)', borderRadius: '8px', border: '1px solid var(--border)' }}>
                <button
                  type="button"
                  className="accordion-header"
                  onClick={() => setExpandedId(isOpen ? null : ev.claim_id)}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                    <code>{ev.claim_id}</code>
                    {statusBadge(ev.verification_status)}
                    <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>{ev.claim}</span>
                  </div>
                  {isOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
                {isOpen && (
                  <div style={{ marginTop: '10px', paddingTop: '8px', borderTop: '1px solid var(--border)', fontSize: '0.84rem' }}>
                    <div className="muted" style={{ marginBottom: '6px' }}>
                      <strong>Supporting Passage:</strong> “{ev.supporting_passage}”
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }} className="muted">
                      <span>
                        Source: <strong>{ev.source_name}</strong> ({ev.reporting_period} • {ev.publication_date}) • Reliability: {ev.reliability_tier}
                      </span>
                      <a href={ev.source_url} target="_blank" rel="noreferrer">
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

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Security &amp; Verification Audit Log</h3>
        </div>
        {(securityEvents || []).length === 0 ? (
          <p className="muted">No external Shock Lab / manipulation events logged yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Event ID</th>
                  <th>Symbol</th>
                  <th>Title</th>
                  <th>Result</th>
                  <th>Detection Reason</th>
                </tr>
              </thead>
              <tbody>
                {securityEvents.map((se) => (
                  <tr key={se.event_id}>
                    <td><code>{se.event_id}</code></td>
                    <td><strong>{se.symbol}</strong></td>
                    <td>{se.title}</td>
                    <td>
                      <span className={`badge ${se.security_result === 'safe_verified' ? 'badge-green' : se.security_result === 'blocked_prompt_injection' ? 'badge-red' : 'badge-amber'}`}>
                        {se.security_result}
                      </span>
                    </td>
                    <td className="muted" style={{ fontSize: '0.82rem' }}>{se.detection_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
