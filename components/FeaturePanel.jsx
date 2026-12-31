'use client';

import { useState } from 'react';

const CORE_ROWS = [
  {
    label: 'Pitch (F0) mean',
    key: 'f0_mean',
    unit: 'Hz',
    min: 60,
    max: 350,
    flagId: null,
    fmt: (v) => v.toFixed(1),
    desc: 'Average fundamental vocal frequency from YIN pitch tracker.',
  },
  {
    label: 'Jitter (local)',
    key: 'jitter_local',
    unit: '',
    min: 0,
    max: 0.08,
    flagId: 'low_jitter',
    fmt: (v) => v.toFixed(4),
    desc: 'Cycle-to-cycle pitch period perturbation. Very low values (< 0.015) signal synthetic smoothness.',
  },
  {
    label: 'Shimmer (local)',
    key: 'shimmer_local',
    unit: '',
    min: 0,
    max: 0.25,
    flagId: 'low_shimmer',
    fmt: (v) => v.toFixed(4),
    desc: 'Frame-to-frame amplitude variation across voiced frames.',
  },
  {
    label: 'Spectral centroid',
    key: 'centroid_mean',
    unit: 'Hz',
    min: 0,
    max: 4500,
    flagId: null,
    fmt: (v) => v.toFixed(0),
    desc: 'Center of mass of the spectrum — tracks perceived brightness.',
  },
  {
    label: 'Spectral bandwidth',
    key: 'bandwidth_mean',
    unit: 'Hz',
    min: 0,
    max: 3000,
    flagId: null,
    fmt: (v) => v.toFixed(0),
    desc: 'Spread of spectral energy around the centroid.',
  },
  {
    label: 'Spectral rolloff (85%)',
    key: 'rolloff_mean',
    unit: 'Hz',
    min: 0,
    max: 8000,
    flagId: 'hf_artifact',
    fmt: (v) => v.toFixed(0),
    desc: 'Frequency below which 85% of total spectral magnitude resides.',
  },
  {
    label: 'Spectral flatness',
    key: 'flatness_mean',
    unit: '',
    min: 0,
    max: 0.5,
    flagId: 'spectral_flatness',
    fmt: (v) => v.toFixed(3),
    desc: 'Noise-likeness of spectrum. Elevated values can indicate neural vocoder artifacts.',
  },
  {
    label: 'Zero-crossing rate',
    key: 'zcr_mean',
    unit: '',
    min: 0,
    max: 0.35,
    flagId: null,
    fmt: (v) => v.toFixed(3),
    desc: 'Rate of sign changes in the waveform across frames.',
  },
  {
    label: 'RMS energy std',
    key: 'rms_std',
    unit: '',
    min: 0,
    max: 0.12,
    flagId: 'flat_energy',
    fmt: (v) => v.toFixed(4),
    desc: 'Energy variability across frames — very flat energy can suggest synthetic speech.',
  },
];

export default function FeaturePanel({ featureMap, heuristicFlags, contextAdjustments }) {
  const [tab, setTab] = useState('core');
  const [expandedKey, setExpandedKey] = useState(null);

  if (!featureMap) {
    return (
      <div className="text-sm text-slate-500 py-8 text-center">
        Run an analysis or try a demo sample to explore 55-D acoustic telemetry.
      </div>
    );
  }

  const flaggedIds = new Set((heuristicFlags || []).map((f) => f.id));

  const mfccs = Array.from({ length: 13 }, (_, i) => ({
    idx: i + 1,
    mean: featureMap[`mfcc${i + 1}_mean`] ?? featureMap[`mfcc${i + 1}Mean`] ?? 0,
  }));
  const maxAbsMfcc = Math.max(1, ...mfccs.map((m) => Math.abs(m.mean)));

  const contrasts = Array.from({ length: 7 }, (_, i) => ({
    idx: i,
    mean: featureMap[`contrast_b${i}_mean`] ?? 0,
  }));
  const maxCon = Math.max(1, ...contrasts.map((c) => Math.abs(c.mean)));

  return (
    <div>
      <div className="flex gap-1 p-1 rounded-lg bg-panel2/80 border border-line/70 mb-3 text-xs">
        {[
          { id: 'core', label: 'Core' },
          { id: 'mfcc', label: 'MFCC' },
          { id: 'contrast', label: 'Contrast' },
          { id: 'context', label: 'Context' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`flex-1 py-1 rounded-md font-medium transition-colors ${
              tab === t.id
                ? 'bg-accent/15 text-accent border border-accent/30'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'core' && (
        <div className="space-y-1">
          {CORE_ROWS.map((r) => {
            const val = featureMap[r.key] ?? 0;
            const pct = Math.max(0, Math.min(100, ((val - r.min) / (r.max - r.min)) * 100));
            const flagged = r.flagId ? flaggedIds.has(r.flagId) : false;
            const isOpen = expandedKey === r.key;

            return (
              <div
                key={r.key}
                onClick={() => setExpandedKey(isOpen ? null : r.key)}
                className={`cursor-pointer rounded-md px-2 py-1.5 transition-colors ${
                  flagged
                    ? 'bg-danger/10 border border-danger/25'
                    : 'hover:bg-panel2/70 border border-transparent'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className={`text-xs flex items-center gap-1.5 ${flagged ? 'text-danger font-medium' : 'text-slate-300'}`}>
                    {flagged && <span className="w-1.5 h-1.5 rounded-full bg-danger" />}
                    {r.label}
                  </span>
                  <span className={`font-mono text-xs tabular-nums ${flagged ? 'text-danger' : 'text-slate-200'}`}>
                    {r.fmt(val)}
                    {r.unit ? <span className="text-slate-500 ml-0.5">{r.unit}</span> : null}
                  </span>
                </div>
                <div className="mt-1 h-1 w-full rounded-full bg-[#1c2633] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${flagged ? 'bg-danger' : 'bg-accent/70'}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
                {isOpen && (
                  <p className="mt-1.5 text-[11px] leading-snug text-slate-400 animate-fade-in">
                    {r.desc}
                  </p>
                )}
              </div>
            );
          })}
          <p className="text-[10px] text-slate-500 pt-1 text-center">Click any metric to inspect details</p>
        </div>
      )}

      {tab === 'mfcc' && (
        <div className="space-y-1.5 animate-fade-in">
          <div className="text-[11px] text-slate-400 mb-2">
            13 MFCC means (128-mel dB spectrogram, ortho DCT-II)
          </div>
          {mfccs.map((m) => {
            const pct = Math.min(100, (Math.abs(m.mean) / maxAbsMfcc) * 100);
            const positive = m.mean >= 0;
            return (
              <div key={m.idx} className="grid grid-cols-[44px_1fr_54px] items-center gap-2 text-[11px] font-mono">
                <span className="text-slate-400">C{m.idx}</span>
                <div className="h-2 rounded-full bg-[#1c2633] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${positive ? 'bg-accent/80' : 'bg-sky-400/80'}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <span className="text-right text-slate-300 tabular-nums">{m.mean.toFixed(1)}</span>
              </div>
            );
          })}
        </div>
      )}

      {tab === 'contrast' && (
        <div className="space-y-2 animate-fade-in">
          <div className="text-[11px] text-slate-400 mb-2">
            7-band spectral contrast means (dB peak − valley)
          </div>
          {contrasts.map((c) => {
            const pct = Math.min(100, (Math.abs(c.mean) / maxCon) * 100);
            return (
              <div key={c.idx} className="grid grid-cols-[54px_1fr_54px] items-center gap-2 text-[11px] font-mono">
                <span className="text-slate-400">Band {c.idx}</span>
                <div className="h-2.5 rounded-full bg-[#1c2633] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-violet-400/80 transition-all duration-500"
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <span className="text-right text-slate-300 tabular-nums">{c.mean.toFixed(1)}</span>
              </div>
            );
          })}
        </div>
      )}

      {tab === 'context' && (
        <div className="space-y-2 animate-fade-in text-xs">
          <div className="text-slate-400">Contextual escalation multipliers applied to this call:</div>
          {contextAdjustments && contextAdjustments.length > 0 ? (
            <ul className="space-y-1.5">
              {contextAdjustments.map((adj, i) => (
                <li
                  key={i}
                  className="p-2 rounded-md bg-warn/10 border border-warn/25 text-amber-200 flex items-start gap-2"
                >
                  <span>▲</span>
                  <span>{adj}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="p-3 rounded-md bg-safe/10 border border-safe/25 text-safe">
              No extra risk escalation applied (verified contact &amp; standard context).
            </div>
          )}
        </div>
      )}
    </div>
  );
}
