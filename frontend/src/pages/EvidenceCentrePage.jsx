import React, { useState } from 'react';
import { ShieldCheck, ExternalLink, CheckCircle2, AlertTriangle, XCircle } from 'lucide-react';

export default function EvidenceCentrePage({ research, securityEvents }) {
  const [filter, setFilter] = useState('all');
  if (!research) return <div className="card">Select a company to inspect evidence.</div>;

  const evidence = research.evidence || [];
  const filtered = filter === 'all' ? evidence : evidence.filter((e) => e.verification_status === filter);

  const statusBadge = (status) => {
    if (status === 'verified') return <span className="badge badge-green"><CheckCircle2 size={13} /> Verified</span>;
    if (status === 'conflicting') return <span className="badge badge-red"><XCircle size={13} /> Conflicting</span>;
    return <span className="badge badge-amber"><AlertTriangle size={13} /> Unverified</span>;
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title" style={{ fontSize: '1.2rem' }}>
            <ShieldCheck size={20} color="var(--green)" /> Evidence &amp; Trust Centre
          </h2>
          <div style={{ display: 'flex', gap: '6px' }}>
            {['all', 'verified', 'unverified', 'conflicting'].map((f) => (
              <button
                key={f}
                className={`btn ${filter === f ? 'btn-primary' : ''}`}
                onClick={() => setFilter(f)}
              >
                {f.charAt(0).toUpperCase() + f.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Claim ID</th>
                <th>Claim &amp; Supporting Passage</th>
                <th>Source &amp; Period</th>
                <th>Reliability</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((ev) => (
                <tr key={ev.claim_id}>
                  <td><code>{ev.claim_id}</code></td>
                  <td>
                    <div style={{ fontWeight: 600, marginBottom: '4px' }}>{ev.claim}</div>
                    <div className="muted" style={{ fontSize: '0.8rem' }}>
                      “{ev.supporting_passage}”
                    </div>
                    {ev.notes && (
                      <div className="muted" style={{ fontSize: '0.75rem', marginTop: '4px' }}>
                        Note: {ev.notes}
                      </div>
                    )}
                  </td>
                  <td>
                    <div>{ev.source_name}</div>
                    <div className="muted" style={{ fontSize: '0.76rem' }}>
                      {ev.reporting_period} • {ev.publication_date}
                    </div>
                    <a href={ev.source_url} target="_blank" rel="noreferrer" style={{ fontSize: '0.76rem' }}>
                      Open Source <ExternalLink size={11} />
                    </a>
                  </td>
                  <td><span className="badge badge-blue">{ev.reliability_tier}</span></td>
                  <td>{statusBadge(ev.verification_status)}</td>
                </tr>
              ))}
            </tbody>
          </table>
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
