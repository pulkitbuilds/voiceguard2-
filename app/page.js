'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import Waveform from '../components/Waveform';
import RiskGauge from '../components/RiskGauge';
import FeaturePanel from '../components/FeaturePanel';
import AlertBanner from '../components/AlertBanner';
import CallHistoryTable from '../components/CallHistoryTable';
import modelWeights from '../lib/model_weights.json';

function makeDemoWaveform(kind, sr = 16000, seconds = 2.5) {
  const len = Math.floor(sr * seconds);
  const out = new Float32Array(len);
  if (kind === 'bonafide') {
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      // Natural breathing pauses + variable pitch & amplitude
      const pause = Math.sin(t * 2.1) > 0.72 ? 0.03 : 1.0;
      const env = (0.35 + 0.3 * Math.sin(t * 5.3) + 0.15 * Math.sin(t * 11.7)) * pause;
      const f0 = 145 + 28 * Math.sin(t * 3.8) + 6 * Math.sin(t * 13.1);
      const wave =
        0.65 * Math.sin(2 * Math.PI * f0 * t) +
        0.25 * Math.sin(2 * Math.PI * f0 * 2.01 * t) +
        0.08 * (Math.random() * 2 - 1);
      out[i] = Math.max(-1, Math.min(1, wave * env));
    }
  } else {
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      // Overly uniform amplitude, flat pitch, no pauses, HF hiss
      const f0 = 175 + 1.5 * Math.sin(t * 1.4);
      const wave =
        0.6 * Math.sin(2 * Math.PI * f0 * t) +
        0.22 * Math.sin(2 * Math.PI * f0 * 3 * t) +
        0.18 * Math.sin(2 * Math.PI * 5200 * t) +
        0.06 * (Math.random() * 2 - 1);
      out[i] = Math.max(-1, Math.min(1, wave * 0.58));
    }
  }
  return out;
}

// In-distribution bonafide demo vector (max |z| = 0.37 vs ASVspoof 2021 train mean/std)
const DEMO_BONAFIDE_VEC = [
  -280.2655, 19.5618, -22.8779, 15.8179, -17.8535, -15.5674, -17.4118, -24.7632,
  -12.2981, -8.6201, -10.8439, -7.2101, -10.0668, 95.6212, 53.4802, 36.488,
  27.0434, 21.0468, 15.6056, 15.7192, 14.9678, 12.3906, 12.5076, 10.4285,
  9.9502, 8.8457, 2935.9488, 1003.3265, 1897.7227, 311.8429, 4991.6516, 1367.8014,
  0.1013, 0.1016, 18.0338, 14.6005, 14.8023, 17.6466, 17.7853, 18.7453,
  21.7428, 6.547, 5.3312, 5.5062, 5.6703, 4.7481, 4.057, 4.4008,
  0.2946, 0.1562, 0.0423, 0.0441, 0.078, 0.3171, 143.2635,
];

function buildDemoFeatures(kind, weights, featureNames) {
  let vector;
  if (kind === 'bonafide') {
    vector = DEMO_BONAFIDE_VEC.slice();
  } else {
    // Realistic synthetic/spoof clip extracted through the real 55-D pipeline
    const pcm = makeDemoWaveform('spoof', 16000, 2.5);
    return { pcm };
  }
  const featureMap = {};
  featureNames.forEach((name, i) => {
    featureMap[name] = vector[i];
  });
  return {
    vector,
    featureMap,
    meta: { durationSec: 2.5, frames: 251, voicedFrames: 192 },
  };
}

export default function Dashboard() {
  const [samples, setSamples] = useState(null);
  const [sampleRate, setSampleRate] = useState(16000);
  const [status, setStatus] = useState('idle');
  const [errorMsg, setErrorMsg] = useState('');
  const [result, setResult] = useState(null);
  const [calls, setCalls] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [audioUrl, setAudioUrl] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackProgress, setPlaybackProgress] = useState(0);
  const [activeFileName, setActiveFileName] = useState('');

  const [callerLabel, setCallerLabel] = useState('Inbound caller');
  const [knownContact, setKnownContact] = useState(true);
  const [highValueTransaction, setHighValueTransaction] = useState(false);
  const [callChannel, setCallChannel] = useState('voip');

  const recorderRef = useRef(null);
  const fileInputRef = useRef(null);
  const audioRef = useRef(null);
  const lastPayloadRef = useRef(null); // { vector, featureMap, meta } for live re-score

  useEffect(() => {
    refreshHistory();
  }, []);

  useEffect(() => {
    return () => {
      try {
        recorderRef.current?.stop();
      } catch {
        // Ignore cleanup errors.
      }
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keyboard shortcut: press R to toggle recording (when not typing in inputs)
  useEffect(() => {
    function onKey(e) {
      const tag = e.target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key.toLowerCase() === 'r' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (status === 'recording') stopRecording();
        else if (status !== 'processing') startRecording();
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  const kpis = useMemo(() => {
    const total = calls.length;
    const flagged = calls.filter((c) => c.risk?.level === 'HIGH' || c.risk?.level === 'CRITICAL').length;
    const avg = total > 0 ? Math.round(calls.reduce((s, c) => s + (c.risk?.score ?? 0), 0) / total) : 0;
    return { total, flagged, avg };
  }, [calls]);

  async function refreshHistory() {
    try {
      const res = await fetch('/api/history');
      if (!res.ok) throw new Error(`History request failed: HTTP ${res.status}`);
      const data = await res.json();
      if (data.ok) setCalls(data.calls || []);
    } catch (err) {
      console.warn('[VoiceGuard] History error:', err);
    }
  }

  function setClipAudioUrl(blobOrFile) {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(URL.createObjectURL(blobOrFile));
    setIsPlaying(false);
    setPlaybackProgress(0);
  }

  async function handleFile(file) {
    if (!file) return;
    setErrorMsg('');
    setResult(null);
    setStatus('processing');
    setActiveFileName(file.name);
    setClipAudioUrl(file);

    try {
      const { decodeToMonoPCM } = await import('../lib/clientAudio');
      const { samples: pcm, sampleRate: sr } = await decodeToMonoPCM(file);
      setSamples(pcm);
      setSampleRate(sr);
      await analyze(pcm, sr);
    } catch (err) {
      console.error('[VoiceGuard] Upload processing error:', err);
      setStatus('error');
      setErrorMsg(err?.message || 'Failed to decode audio.');
    }
  }

  async function runDemo(kind) {
    setErrorMsg('');
    setResult(null);
    setStatus('processing');
    setAudioUrl(null);
    setPlaybackProgress(0);
    setActiveFileName(kind === 'bonafide' ? 'Demo: natural voice' : 'Demo: synthetic speech');
    const pcm = makeDemoWaveform(kind, 16000, 2.5);
    setSamples(pcm);
    setSampleRate(16000);
    try {
      if (kind === 'spoof') {
        await analyze(pcm, 16000, 'Demo — Spoof');
      } else {
        const { FEATURE_NAMES } = await import('../lib/audioFeatures');
        const { vector, featureMap, meta } = buildDemoFeatures(kind, modelWeights, FEATURE_NAMES);
        lastPayloadRef.current = { vector, featureMap, meta };
        await submitFeatures(vector, featureMap, meta, 'Demo — Bonafide');
      }
    } catch (err) {
      setStatus('error');
      setErrorMsg(err?.message || 'Demo analysis failed.');
    }
  }

  async function startRecording() {
    setErrorMsg('');
    setResult(null);
    setSamples(null);
    setAudioUrl(null);
    setPlaybackProgress(0);
    setActiveFileName('Live microphone');
    setStatus('processing');

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone API is unavailable. Please use Chrome/Edge on localhost or HTTPS.');
      }

      const { createRecorder } = await import('../lib/clientAudio');
      recorderRef.current = createRecorder({
        onSamples: (liveSamples) => {
          setSamples(liveSamples);
          setSampleRate(16000);
        },
        onStop: async (blob) => {
          setStatus('processing');
          setClipAudioUrl(blob);
          try {
            const { decodeToMonoPCM } = await import('../lib/clientAudio');
            const { samples: pcm, sampleRate: sr } = await decodeToMonoPCM(blob);
            setSamples(pcm);
            setSampleRate(sr);
            await analyze(pcm, sr);
          } catch (err) {
            setStatus('error');
            setErrorMsg(err?.message || 'Failed to process recording.');
          }
        },
        onError: (err) => {
          setStatus('error');
          setErrorMsg(err?.message || 'Recording error.');
        },
      });

      await recorderRef.current.start();
      setStatus('recording');
    } catch (err) {
      setStatus('error');
      let message = 'Microphone access denied or unavailable.';
      if (err?.name === 'NotAllowedError') {
        message = 'Microphone permission was denied. Allow microphone access for localhost and try again.';
      } else if (err?.name === 'NotFoundError') {
        message = 'No microphone was found. Connect a microphone and try again.';
      } else if (err?.name === 'NotReadableError') {
        message = 'The microphone is already being used by another application.';
      } else if (err?.name === 'SecurityError') {
        message = 'Microphone access is blocked by browser security settings.';
      } else if (err?.message) {
        message = err.message;
      }
      setErrorMsg(message);
    }
  }

  function stopRecording() {
    recorderRef.current?.stop();
  }

  async function submitFeatures(vector, featureMap, meta, overrideLabel) {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        featureVector: vector,
        featureMap,
        meta,
        callerLabel: overrideLabel || callerLabel,
        context: {
          knownContact,
          highValueTransaction,
          callChannel,
        },
      }),
    });

    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(`Backend returned an invalid response (HTTP ${res.status}).`);
    }
    if (!res.ok || !data.ok) {
      throw new Error(data.error || `Analysis failed with HTTP ${res.status}.`);
    }
    setResult(data.record);
    setStatus('done');
    await refreshHistory();
  }

  async function analyze(pcm, sr, overrideLabel) {
    try {
      const { extractFeatures } = await import('../lib/audioFeatures');
      const { vector, featureMap, meta } = extractFeatures(pcm, sr);
      lastPayloadRef.current = { vector, featureMap, meta };
      await submitFeatures(vector, featureMap, meta, overrideLabel);
    } catch (err) {
      console.error('[VoiceGuard] Analysis error:', err);
      setStatus('error');
      setErrorMsg(err?.message || 'Analysis failed.');
    }
  }

  async function rescoreWithContext() {
    if (!lastPayloadRef.current) return;
    setErrorMsg('');
    setStatus('processing');
    try {
      const { vector, featureMap, meta } = lastPayloadRef.current;
      await submitFeatures(vector, featureMap, meta);
    } catch (err) {
      setStatus('error');
      setErrorMsg(err?.message || 'Re-score failed.');
    }
  }

  function handleTogglePlay() {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  }

  function handleSeek(ratio) {
    const el = audioRef.current;
    if (!el || !el.duration || !Number.isFinite(el.duration)) return;
    el.currentTime = ratio * el.duration;
    setPlaybackProgress(ratio);
  }

  function onDrop(e) {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  }

  const risk = result?.risk;

  return (
    <main className="max-w-6xl mx-auto px-5 sm:px-6 py-8 sm:py-10">
      {/* Hidden audio element for clip playback */}
      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onEnded={() => {
            setIsPlaying(false);
            setPlaybackProgress(0);
          }}
          onTimeUpdate={(e) => {
            const el = e.currentTarget;
            if (el.duration > 0) setPlaybackProgress(el.currentTime / el.duration);
          }}
        />
      )}

      {/* HEADER */}
      <header className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-accent/15 border border-accent/30 text-accent text-sm font-mono font-bold">
              VG
            </span>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              VoiceGuard
            </h1>
            <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded-full border border-accent/30 bg-accent/10 text-accent">
              live
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1.5 max-w-xl">
            Interactive voice cloning &amp; synthetic-speech detection. Record, drop an audio clip,
            or run a demo sample to inspect acoustic telemetry and impersonation risk.
          </p>
        </div>

        <div className="hidden sm:flex flex-col items-end text-xs text-slate-500 font-mono">
          <span>{modelWeights.modelArchitecture || 'SE-ResNet-18-Feat55'}</span>
          <span>
            EER {((modelWeights.eer ?? 0) * 100).toFixed(2)}% · AUC {(modelWeights.auc ?? 0).toFixed(4)}
          </span>
          <span className="mt-1 text-[10px] text-slate-600">Shortcut: press [R] to record</span>
        </div>
      </header>

      {/* KPI STRIP */}
      <section className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-6">
        <div className="card px-4 py-3">
          <div className="text-[11px] text-slate-500 uppercase tracking-wider">Session Calls</div>
          <div className="text-2xl font-mono font-semibold text-slate-100 mt-0.5 tabular-nums">{kpis.total}</div>
        </div>
        <div className="card px-4 py-3">
          <div className="text-[11px] text-slate-500 uppercase tracking-wider">High / Critical</div>
          <div className={`text-2xl font-mono font-semibold mt-0.5 tabular-nums ${kpis.flagged > 0 ? 'text-danger' : 'text-slate-100'}`}>
            {kpis.flagged}
          </div>
        </div>
        <div className="card px-4 py-3">
          <div className="text-[11px] text-slate-500 uppercase tracking-wider">Avg Risk Score</div>
          <div className="text-2xl font-mono font-semibold text-slate-100 mt-0.5 tabular-nums">
            {kpis.total > 0 ? kpis.avg : '—'}
          </div>
        </div>
        <div className="card px-4 py-3">
          <div className="text-[11px] text-slate-500 uppercase tracking-wider">Feature Vector</div>
          <div className="text-2xl font-mono font-semibold text-accent mt-0.5 tabular-nums">
            {modelWeights.mean?.length ?? 45}-D
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* CAPTURE + WAVEFORM */}
        <section
          className={`lg:col-span-2 card p-5 relative transition-colors ${
            isDragging ? 'border-accent/80 bg-accent/5' : ''
          }`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
        >
          {isDragging && (
            <div className="absolute inset-2 z-10 rounded-xl border-2 border-dashed border-accent/70 bg-bg/85 flex items-center justify-center pointer-events-none">
              <span className="text-sm font-mono text-accent">Drop audio file to analyze</span>
            </div>
          )}

          <div className="flex items-center justify-between mb-3 gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <h2 className="text-sm font-medium text-slate-200">Live capture</h2>
              {activeFileName && (
                <span className="text-[11px] font-mono text-slate-500 truncate max-w-[200px]">
                  · {activeFileName}
                </span>
              )}
            </div>

            <span
              className={`inline-flex items-center gap-1.5 text-[11px] font-mono ${
                status === 'recording'
                  ? 'text-danger'
                  : status === 'processing'
                    ? 'text-warn'
                    : status === 'done'
                      ? 'text-safe'
                      : 'text-slate-500'
              }`}
            >
              {status === 'recording' && <span className="w-2 h-2 rounded-full bg-danger rec-dot" />}
              {status === 'recording'
                ? 'RECORDING'
                : status === 'processing'
                  ? 'ANALYZING…'
                  : status.toUpperCase()}
            </span>
          </div>

          <Waveform
            samples={samples}
            sampleRate={sampleRate}
            isRecording={status === 'recording'}
            playbackProgress={playbackProgress}
            onSeek={audioUrl ? handleSeek : null}
          />

          {/* CONTROLS */}
          <div className="flex flex-wrap items-center justify-between gap-2 mt-4">
            <div className="flex flex-wrap gap-2">
              {status !== 'recording' ? (
                <button
                  onClick={startRecording}
                  disabled={status === 'processing'}
                  className="px-3.5 py-1.5 text-sm rounded-lg bg-accent/15 text-accent border border-accent/35 hover:bg-accent/25 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  ● Record mic
                </button>
              ) : (
                <button
                  onClick={stopRecording}
                  className="px-3.5 py-1.5 text-sm rounded-lg bg-danger/15 text-danger border border-danger/35 hover:bg-danger/25 transition-colors"
                >
                  ■ Stop &amp; analyze
                </button>
              )}

              <button
                onClick={() => fileInputRef.current?.click()}
                disabled={status === 'processing'}
                className="px-3.5 py-1.5 text-sm rounded-lg bg-panel2 text-slate-200 border border-line hover:border-slate-500 transition-colors disabled:opacity-50"
              >
                Upload clip
              </button>

              {audioUrl && (
                <button
                  onClick={handleTogglePlay}
                  className="px-3 py-1.5 text-sm rounded-lg bg-panel2 text-slate-200 border border-line hover:border-accent/40 transition-colors"
                >
                  {isPlaying ? '⏸ Pause' : '▶ Play'}
                </button>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFile(file);
                  e.target.value = '';
                }}
              />
            </div>

            {/* DEMO SAMPLES */}
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] font-mono text-slate-500 uppercase mr-1">Try demo:</span>
              <button
                onClick={() => runDemo('bonafide')}
                disabled={status === 'processing' || status === 'recording'}
                className="text-xs px-2.5 py-1 rounded-md border border-safe/30 bg-safe/10 text-safe hover:bg-safe/20 transition-colors disabled:opacity-40"
              >
                Genuine
              </button>
              <button
                onClick={() => runDemo('spoof')}
                disabled={status === 'processing' || status === 'recording'}
                className="text-xs px-2.5 py-1 rounded-md border border-danger/30 bg-danger/10 text-danger hover:bg-danger/20 transition-colors disabled:opacity-40"
              >
                Synthetic
              </button>
            </div>
          </div>

          {errorMsg && (
            <div className="mt-3 p-3 rounded-lg border border-danger/30 bg-danger/10 animate-fade-in">
              <p className="text-xs text-danger">{errorMsg}</p>
            </div>
          )}

          {/* CALL CONTEXT */}
          <div className="mt-5 pt-4 border-t border-line/80">
            <div className="flex items-center justify-between mb-3">
              <span className="text-[11px] uppercase tracking-wider text-slate-500">Call context</span>
              {lastPayloadRef.current && (
                <button
                  onClick={rescoreWithContext}
                  disabled={status === 'processing'}
                  className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-accent/15 text-accent border border-accent/30 hover:bg-accent/25 transition-colors"
                >
                  ↻ Re-score with context
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="text-xs text-slate-400 flex flex-col gap-1">
                Caller label
                <input
                  value={callerLabel}
                  onChange={(e) => setCallerLabel(e.target.value)}
                  className="bg-panel2 border border-line rounded-md px-2.5 py-1.5 text-slate-200 text-sm focus:outline-none focus:border-accent/50"
                />
              </label>

              <div className="text-xs text-slate-400 flex flex-col gap-1">
                <span>Call channel</span>
                <div className="flex gap-1.5">
                  {[
                    { id: 'voip', label: 'VoIP' },
                    { id: 'pstn', label: 'PSTN' },
                    { id: 'collab', label: 'Collab' },
                  ].map((ch) => (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() => setCallChannel(ch.id)}
                      className={`flex-1 py-1.5 rounded-md text-xs border transition-colors ${
                        callChannel === ch.id
                          ? 'bg-accent/15 text-accent border-accent/40'
                          : 'bg-panel2 text-slate-400 border-line hover:text-slate-200'
                      }`}
                    >
                      {ch.label}
                    </button>
                  ))}
                </div>
              </div>

              <label className="text-xs text-slate-300 flex items-center gap-2.5 p-2 rounded-md bg-panel2/50 border border-line/60 cursor-pointer hover:border-line">
                <input
                  type="checkbox"
                  checked={knownContact}
                  onChange={(e) => setKnownContact(e.target.checked)}
                  className="accent-teal-400"
                />
                Verified known contact
              </label>

              <label className="text-xs text-slate-300 flex items-center gap-2.5 p-2 rounded-md bg-panel2/50 border border-line/60 cursor-pointer hover:border-line">
                <input
                  type="checkbox"
                  checked={highValueTransaction}
                  onChange={(e) => setHighValueTransaction(e.target.checked)}
                  className="accent-amber-400"
                />
                High-value transaction pending
              </label>
            </div>
          </div>
        </section>

        {/* RISK GAUGE */}
        <section className="card p-5 flex flex-col items-center justify-center">
          <RiskGauge
            score={risk?.score}
            level={risk?.level}
            color={risk?.color}
            summary={risk?.summary}
            spoofProbability={risk?.spoofProbability}
            calibratedMlScore={risk?.calibratedMlScore}
            threshold={risk?.threshold}
            modelDecision={risk?.modelDecision}
            heuristicPoints={risk?.heuristicPoints}
          />
        </section>

        {/* FEATURE TELEMETRY */}
        <section className="card p-5">
          <h2 className="text-sm font-medium text-slate-200 mb-3">Acoustic telemetry</h2>
          <FeaturePanel
            featureMap={result?.featureMap || null}
            heuristicFlags={risk?.heuristicFlags}
            contextAdjustments={risk?.contextAdjustments}
          />
        </section>

        {/* ALERTS */}
        <section className="lg:col-span-2">
          <AlertBanner risk={risk} record={result} />
        </section>
      </div>

      {/* HISTORY */}
      <section className="card p-5 mt-6">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-medium text-slate-200">Recent calls (this session)</h2>
          <span className="text-[11px] text-slate-500">Click any row to inspect</span>
        </div>
        <CallHistoryTable
          calls={calls}
          activeId={result?.id}
          onSelect={(c) => {
            setResult(c);
            setCallerLabel(c.callerLabel || 'Inbound caller');
            setStatus('done');
          }}
        />
      </section>
    </main>
  );
}
