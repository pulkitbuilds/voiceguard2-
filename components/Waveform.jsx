'use client';

import { useEffect, useMemo, useRef, useState } from 'react';

export default function Waveform({
  samples,
  sampleRate = 16000,
  height = 136,
  isRecording = false,
  playbackProgress = 0, // 0..1
  onSeek,
}) {
  const canvasRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);

  const stats = useMemo(() => {
    if (!samples || samples.length === 0) return null;
    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i];
      const av = Math.abs(v);
      if (av > peak) peak = av;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / samples.length);
    const duration = samples.length / (sampleRate || 16000);
    return { peak, rms, duration };
  }, [samples, sampleRate]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    const width = canvas.clientWidth || 600;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    // Background grid (oscilloscope feel)
    ctx.strokeStyle = isRecording ? 'rgba(248,113,113,0.08)' : 'rgba(94,234,212,0.06)';
    ctx.lineWidth = 1;
    for (let x = 0; x < width; x += 36) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 0; y < height; y += 34) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.strokeStyle = 'rgba(148,163,184,0.2)';
    ctx.stroke();

    if (!samples || samples.length === 0) {
      ctx.fillStyle = 'rgba(148,163,184,0.5)';
      ctx.font = '13px ui-monospace, monospace';
      ctx.fillText('no signal — record, drop, upload a clip, or run a demo sample', 16, height / 2 + 4);
      return;
    }

    const step = Math.max(1, Math.floor(samples.length / width));
    const accent = isRecording ? '#f87171' : '#5eead4';
    const dim = isRecording ? 'rgba(248,113,113,0.22)' : 'rgba(94,234,212,0.22)';

    const playheadX = playbackProgress > 0 ? Math.round(playbackProgress * width) : -1;

    // Draw played vs unplayed waveform segments
    for (let pass = 0; pass < 2; pass++) {
      ctx.beginPath();
      ctx.strokeStyle = pass === 0 ? (playheadX > 0 ? dim : accent) : accent;
      ctx.lineWidth = 1.5;

      const xStart = pass === 0 ? (playheadX > 0 ? playheadX : 0) : 0;
      const xEnd = pass === 0 ? width : Math.max(0, playheadX);
      if (pass === 1 && playheadX <= 0) continue;

      for (let x = xStart; x < xEnd; x++) {
        const start = x * step;
        let min = 1;
        let max = -1;
        for (let i = start; i < Math.min(start + step, samples.length); i++) {
          const v = samples[i];
          if (v < min) min = v;
          if (v > max) max = v;
        }
        if (min > max) {
          min = 0;
          max = 0;
        }
        const yMin = height / 2 - max * (height / 2 - 8);
        const yMax = height / 2 - min * (height / 2 - 8);
        ctx.moveTo(x, yMin);
        ctx.lineTo(x, yMax);
      }
      ctx.stroke();
    }

    // Playhead line
    if (playheadX > 0 && playheadX < width) {
      ctx.beginPath();
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 1.5;
      ctx.moveTo(playheadX, 0);
      ctx.lineTo(playheadX, height);
      ctx.stroke();
    }

    // Hover crosshair
    if (hoverInfo) {
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(226,232,240,0.45)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.moveTo(hoverInfo.x, 0);
      ctx.lineTo(hoverInfo.x, height);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [samples, sampleRate, height, isRecording, playbackProgress, hoverInfo]);

  function handleMouseMove(e) {
    if (!samples || samples.length === 0 || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const ratio = x / rect.width;
    const idx = Math.min(samples.length - 1, Math.floor(ratio * samples.length));
    const time = ratio * (samples.length / (sampleRate || 16000));
    setHoverInfo({ x, ratio, time, amp: samples[idx] });
  }

  function handleClick(e) {
    if (!onSeek || !samples || samples.length === 0 || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(ratio);
  }

  return (
    <div className="rounded-lg border border-line/80 bg-[#0d131c] overflow-hidden">
      <div className="relative">
        <canvas
          ref={canvasRef}
          style={{ width: '100%', height: `${height}px` }}
          className={`block ${samples?.length && onSeek ? 'cursor-crosshair' : ''}`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={handleClick}
        />
        {hoverInfo && (
          <div
            className="pointer-events-none absolute top-2 px-2 py-0.5 rounded bg-bg/90 border border-line text-[10px] font-mono text-slate-200 whitespace-nowrap"
            style={{
              left: hoverInfo.ratio > 0.78 ? undefined : `${hoverInfo.x + 8}px`,
              right: hoverInfo.ratio > 0.78 ? `${Math.max(8, (canvasRef.current?.clientWidth || 600) - hoverInfo.x + 8)}px` : undefined,
            }}
          >
            {hoverInfo.time.toFixed(2)}s · amp {hoverInfo.amp.toFixed(3)}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between px-3 py-1.5 bg-panel2/60 border-t border-line/60 text-[11px] font-mono text-slate-400">
        <span>{stats ? `${stats.duration.toFixed(2)}s @ ${(sampleRate / 1000).toFixed(0)}kHz` : '—'}</span>
        <div className="flex items-center gap-4">
          <span>RMS {stats ? stats.rms.toFixed(3) : '—'}</span>
          <span>Peak {stats ? stats.peak.toFixed(3) : '—'}</span>
        </div>
      </div>
    </div>
  );
}
