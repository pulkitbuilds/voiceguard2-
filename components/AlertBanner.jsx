'use client';

import { useEffect, useState } from 'react';

const STYLES = {
  safe: { border: 'border-safe/40', bg: 'bg-safe/5', text: 'text-safe', badge: 'bg-safe/15 text-safe border-safe/30' },
  warn: { border: 'border-warn/40', bg: 'bg-warn/5', text: 'text-warn', badge: 'bg-warn/15 text-warn border-warn/30' },
  danger: { border: 'border-danger/40', bg: 'bg-danger/10', text: 'text-danger', badge: 'bg-danger/15 text-danger border-danger/30' },
};

const SEV_STYLE = {
  high: 'bg-danger/20 text-danger border-danger/40',
  medium: 'bg-warn/20 text-warn border-warn/40',
  low: 'bg-slate-500/20 text-slate-300 border-slate-500/40',
};

export default function AlertBanner({ risk, record }) {
  const [checked, setChecked] = useState({});
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setChecked({});
  }, [record?.id]);

  if (!risk) {
    return (
      <div className="card p-5 text-sm text-slate-500 flex items-center justify-center min-h-[140px]">
        Alerts, acoustic red flags, and analyst verification steps will appear here after analysis.
      </div>
    );
  }

  const s = STYLES[risk.color] || STYLES.safe;

  function toggle(i) {
    setChecked((prev) => ({ ...prev, [i]: !prev[i] }));
  }

  async function copyReport() {
    try {
      await navigator.clipboard.writeText(JSON.stringify(record || { risk }, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div className={`card ${s.border} ${s.bg} border p-5 animate-fade-in`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className={`text-sm font-semibold flex items-center gap-2 ${s.text}`}>
          <span className={`px-2 py-0.5 text-[11px] font-mono rounded-full border ${s.badge}`}>
            {risk.level}
          </span>
          <span>{risk.summary}</span>
        </div>

        <button
          onClick={copyReport}
          className="text-[11px] font-mono px-2.5 py-1 rounded-md bg-panel2 border border-line text-slate-300 hover:border-slate-500 transition-colors"
        >
          {copied ? '✓ Copied JSON' : 'Copy report'}
        </button>
      </div>

      {risk.heuristicFlags?.length > 0 && (
        <div className="mt-3 space-y-1.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-500">
            Detected anomalies ({risk.heuristicFlags.length})
          </div>
          {risk.heuristicFlags.map((f) => (
            <div
              key={f.id}
              className="text-xs text-slate-200 flex items-start gap-2 p-2 rounded-md bg-bg/40 border border-line/50"
            >
              <span className={`shrink-0 uppercase text-[10px] font-mono px-1.5 py-0.5 rounded border ${SEV_STYLE[f.severity] || SEV_STYLE.low}`}>
                {f.severity}
              </span>
              <span>{f.message}</span>
            </div>
          ))}
        </div>
      )}

      {risk.recommendations?.length > 0 && (
        <div className="mt-4 pt-3 border-t border-line/60">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 mb-2">
            Analyst verification checklist
          </div>
          <ul className="space-y-1.5">
            {risk.recommendations.map((r, i) => {
              const done = !!checked[i];
              return (
                <li key={i}>
                  <label className="flex items-start gap-2.5 text-xs cursor-pointer group">
                    <input
                      type="checkbox"
                      checked={done}
                      onChange={() => toggle(i)}
                      className="mt-0.5 accent-teal-400"
                    />
                    <span className={`transition-colors ${done ? 'line-through text-slate-500' : 'text-slate-200 group-hover:text-white'}`}>
                      {r}
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
