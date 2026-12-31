'use client';

import { useEffect, useState } from 'react';

const COLOR_HEX = {
  safe: '#34d399',
  warn: '#fbbf24',
  danger: '#f87171',
};

export default function RiskGauge({
  score,
  level,
  color,
  summary,
  spoofProbability,
  calibratedMlScore,
  threshold,
  modelDecision,
  heuristicPoints,
}) {
  const target = Math.max(0, Math.min(100, score ?? 0));
  const [displayScore, setDisplayScore] = useState(target);

  useEffect(() => {
    const start = displayScore;
    const diff = target - start;
    if (Math.abs(diff) < 0.5) {
      setDisplayScore(target);
      return;
    }
    const duration = 550;
    const startTime = performance.now();
    let rafId;
    const tick = (now) => {
      const t = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplayScore(Math.round(start + diff * eased));
      if (t < 1) rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target]);

  const radius = 86;
  const circumference = 2 * Math.PI * radius;
  const pct = target / 100;
  const dash = circumference * pct;
  const hex = COLOR_HEX[color] || '#5eead4';
  const isCritical = level === 'CRITICAL';
  const mlPct = typeof spoofProbability === 'number' ? Math.round(spoofProbability * 100) : null;
  const rulePct = typeof heuristicPoints === 'number' ? Math.round((heuristicPoints / 60) * 100) : null;

  return (
    <div className="flex flex-col items-center justify-center gap-4 w-full">
      <div className={`relative ${isCritical ? 'pulse-danger' : ''} rounded-full p-1`}>
        <svg width="216" height="216" viewBox="0 0 216 216" className="-rotate-90">
          <defs>
            <filter id="vg-glow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          {/* subtle tick ring */}
          <circle
            cx="108"
            cy="108"
            r={radius + 11}
            fill="none"
            stroke="#232c3a"
            strokeWidth="2"
            strokeDasharray="2 9"
          />
          <circle cx="108" cy="108" r={radius} fill="none" stroke="#1b2430" strokeWidth="14" />
          <circle
            cx="108"
            cy="108"
            r={radius}
            fill="none"
            stroke={hex}
            strokeWidth="14"
            strokeLinecap="round"
            filter="url(#vg-glow)"
            strokeDasharray={`${dash} ${circumference - dash}`}
            style={{ transition: 'stroke-dasharray 700ms cubic-bezier(0.22, 1, 0.36, 1), stroke 350ms ease' }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="font-mono text-5xl font-semibold tabular-nums tracking-tight" style={{ color: hex }}>
            {score == null ? '—' : displayScore}
          </span>
          <span className="text-[11px] text-slate-400 mt-1 font-mono uppercase tracking-wider">risk / 100</span>
        </div>
      </div>

      <div className="text-center">
        <span
          className="inline-flex items-center gap-1.5 text-xs font-mono font-medium px-3 py-1 rounded-full border tracking-wider"
          style={{ color: hex, borderColor: `${hex}55`, backgroundColor: `${hex}14` }}
        >
          <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: hex }} />
          {level || 'AWAITING SIGNAL'}
        </span>
        <div className="text-xs text-slate-400 mt-2 max-w-[240px]">
          {summary || 'Record or upload an audio clip to evaluate impersonation risk.'}
        </div>
      </div>

      {mlPct !== null && (
        <div className="w-full pt-3 mt-1 border-t border-line/70 space-y-2.5">
          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>SE-ResNet-18 (60% wt)</span>
              <span className="font-mono text-slate-200">
                {typeof calibratedMlScore === 'number' ? `${calibratedMlScore}/100` : `${mlPct}%`}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-panel2 overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{
                  width: `${typeof calibratedMlScore === 'number' ? calibratedMlScore : mlPct}%`,
                  backgroundColor: hex,
                }}
              />
            </div>
            <div className="flex justify-between text-[10px] font-mono text-slate-500 mt-1">
              <span>raw prob {mlPct}%</span>
              <span>
                thr {typeof threshold === 'number' ? `${(threshold * 100).toFixed(1)}%` : '74.6%'}
                {modelDecision ? ` → ${modelDecision}` : ''}
              </span>
            </div>
          </div>
          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>Heuristic rules (40% wt)</span>
              <span className="font-mono text-slate-200">{heuristicPoints} / 60 pts</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-panel2 overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-500 bg-amber-400"
                style={{ width: `${rulePct}%` }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
