import { memo } from 'react';
import { Cpu, Award } from 'lucide-react';

function ModelVotesList({ modelVotes }) {
  const phishVotes = modelVotes.filter((m) => m.label === 0).length;
  const legitVotes = modelVotes.length - phishVotes;

  return (
    <div className="saas-card fade-up">
      <div className="card-heading">
        <Cpu size={15} aria-hidden="true" />
        <span>
          {modelVotes.length === 1
            ? 'Active Production Model Assessment'
            : `Ensemble Model Votes (${modelVotes.length} Models)`}
        </span>
      </div>

      <p style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
        {modelVotes.length === 1 ? (
          <>
            Routed assessment from the active production model (
            <span style={{ fontWeight: 600 }}>{modelVotes[0].weight || 'Phase 4 Pipeline'}</span>):{' '}
            <strong style={{ color: phishVotes ? 'var(--danger)' : 'var(--teal)' }}>
              {phishVotes ? 'Phishing' : 'Legitimate'}
            </strong>
            .
          </>
        ) : (
          <>
            <strong>{legitVotes}</strong> of {modelVotes.length} models classify this submission as{' '}
            <span style={{ color: 'var(--teal)', fontWeight: 600 }}>Legitimate</span> ·{' '}
            <strong>{phishVotes}</strong> as{' '}
            <span style={{ color: 'var(--danger)', fontWeight: 600 }}>Phishing</span>.
          </>
        )}
      </p>

      <div className="votes-stack">
        {modelVotes.map((m) => {
          const phishPct = Math.min(100, Math.max(0, Number(m.phishing_probability) || 0));
          const legitPct =
            typeof m.legitimate_probability === 'number'
              ? Math.min(100, Math.max(0, Number(m.legitimate_probability)))
              : Number((100 - phishPct).toFixed(2));
          const isPhish = m.label === 0;
          const barColor = isPhish
            ? '#ff4757'
            : phishPct >= 30
            ? '#ffa502'
            : '#00d4aa';

          return (
            <div
              key={m.name}
              className="vote-item"
              title={`${m.name}: ${phishPct.toFixed(2)}% phishing | ${legitPct.toFixed(2)}% legitimate`}
            >
              <div className="vote-top">
                <div className="vote-model-name">
                  <span>{m.name}</span>
                  {m.weight && (
                    <span className="tag" style={{ fontSize: '10px', padding: '1px 6px' }}>
                      {m.weight}
                    </span>
                  )}
                  {m.is_best && (
                    <span className="tag teal" style={{ fontSize: '10px', padding: '1px 6px' }}>
                      <Award size={10} aria-hidden="true" /> Best
                    </span>
                  )}
                  {m.is_stack && (
                    <span className="tag cyan" style={{ fontSize: '10px', padding: '1px 6px' }}>
                      Stack
                    </span>
                  )}
                </div>

                <div className="vote-right">
                  <span className="vote-prob" style={{ color: barColor }}>
                    {phishPct.toFixed(2)}% Phish
                  </span>
                  <span className={`vote-pill ${isPhish ? 'phish' : 'legit'}`}>
                    {isPhish ? 'PHISHING' : 'LEGITIMATE'}
                  </span>
                </div>
              </div>

              <div className="vote-track" aria-hidden="true">
                <div
                  className="vote-fill"
                  style={{ width: `${phishPct.toFixed(2)}%`, background: barColor }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default memo(ModelVotesList);
