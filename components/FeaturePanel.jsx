'use client';

import { useState } from 'react';

const CORE_ROWS = [
  {
    label: 'Pitch (F0) mean',
    key: 'pitchMean',
    unit: 'Hz',
    min: 50,
    max: 350,
    flagId: null,
    fmt: (v) => v.toFixed(1),
    desc: 'Average fundamental vocal frequency. Typical human speech ranges from 85–255 Hz.',
  },
  {
    label: 'Pitch variability',
    key: 'pitchStd',
    unit: 'Hz',
    min: 0,
    max: 60,
    flagId: 'flat_prosody',
    fmt: (v) => v.toFixed(2),
    desc: 'Standard deviation of F0. Unusually low variability (< 6 Hz) signals flat synthetic prosody.',
  },
  {
    label: 'Jitter',
    key: 'jitter',
    unit: '',
    min: 0,
    max: 0.06,
    flagId: 'low_jitter',
    fmt: (v) => v.toFixed(4),
    desc: 'Cycle-to-cycle pitch perturbation. Neural TTS often produces overly smooth speech (< 0.015).',
  },
  {
    label: 'Shimmer',
    key: 'shimmer',
    unit: '',
    min: 0,
    max: 0.12,
    flagId: 'low_shimmer',
    fmt: (v) => v.toFixed(4),
    desc: 'Frame-to-frame amplitude variation. Very low values (< 0.02) indicate synthetic smoothing.',
  },
  {
    label: 'Spectral flatness',
    key: 'spectralFlatnessMean',
    unit: '',
    min: 0,
    max: 0.8,
    flagId: 'spectral_flatness',
    fmt: (v) => v.toFixed(3),
    desc: 'Noise-likeness of spectrum. Elevated flatness (> 0.35) can indicate neural vocoder artifacts.',
  },
  {
    label: 'Spectral centroid',
    key: 'spectralCentroidMean',
    unit: 'Hz',
    min: 0,
    max: 4500,
    flagId: null,
    fmt: (v) => v.toFixed(0),
    desc: 'Center of mass of the spectrum — tracks perceived brightness of the voice.',
  },
  {
    label: 'HF energy ratio',
    key: 'hfEnergyRatio',
    unit: '',
    min: 0,
    max: 0.5,
    flagId: 'hf_artifact',
    fmt: (v) => v.toFixed(3),
    desc: 'Energy share above 4 kHz. Values > 0.28 may reflect upsampling or synthesis artifacts.',
  },
  {
    label: 'Silence ratio',
    key: 'silenceRatio',
    unit: '',
    min: 0,
    max: 0.5,
    flagId: 'no_breaths',
    fmt: (v) => v.toFixed(3),
    desc: 'Fraction of frames below silence threshold. Real calls have natural pauses & breaths.',
  },
  {
    label: 'Voiced ratio',
    key: 'pitchVoicedRatio',
    unit: '',
    min: 0,
    max: 1,
    flagId: null,
    fmt: (v) => v.toFixed(2),
    desc: 'Proportion of non-silent frames with a confident pitch estimate.',
  },
];

export default function FeaturePanel({ featureMap, heuristicFlags, contextAdjustments }) {
  const [tab, setTab] = useState('core');
  const [expandedKey, setExpandedKey] = useState(null);

  if (!featureMap) {
    return (
      <div className="text-sm text-slate-500 py-8 text-center">
        Run an analysis or try a demo sample to explore acoustic telemetry.
      </div>
    );
  }

  const flaggedIds = new Set((heuristicFlags || []).map((f) => f.id));

  const mfccs = Array.from({ length: 13 }, (_, i) => ({
    idx: i + 1,
    mean: featureMap[`mfcc${i + 1}Mean`] ?? 0,
    std: featureMap[`mfcc${i + 1}Std`] ?? 0,
  }));
  const maxAbsMfcc = Math.max(1, ...mfccs.map((m) => Math.abs(m.mean)));

  return (
    <div>
      {/* Tabs */}
      <div className="flex gap-1 p-1 rounded-lg bg-panel2/80 border border-line/70 mb-3 text-xs">
        {[
          { id: 'core', label: 'Core' },
          { id: 'mfcc', label: 'MFCC (13)' },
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
            Mel-Frequency Cepstral Coefficient means (normalized bar width)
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
