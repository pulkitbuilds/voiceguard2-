'use client';

import { useMemo, useState } from 'react';

const COLOR_HEX = { safe: '#34d399', warn: '#fbbf24', danger: '#f87171' };
const LEVELS = ['ALL', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'];

function timeAgo(iso) {
  const diff = Date.now() - new Date(iso).getTime();
  const s = Math.round(diff / 1000);
  if (s < 60) return `${s}s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  return `${h}h ago`;
}

export default function CallHistoryTable({ calls, activeId, onSelect }) {
  const [query, setQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState('ALL');
  const [sortBy, setSortBy] = useState('timestamp'); // 'timestamp' | 'risk' | 'duration'
  const [sortDir, setSortDir] = useState('desc');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (calls || [])
      .filter((c) => {
        if (levelFilter !== 'ALL' && c.risk?.level !== levelFilter) return false;
        if (q && !`${c.callerLabel} ${c.context?.callChannel || ''}`.toLowerCase().includes(q)) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        let av = 0;
        let bv = 0;
        if (sortBy === 'risk') {
          av = a.risk?.score ?? 0;
          bv = b.risk?.score ?? 0;
        } else if (sortBy === 'duration') {
          av = a.durationSec ?? 0;
          bv = b.durationSec ?? 0;
        } else {
          av = new Date(a.timestamp).getTime();
          bv = new Date(b.timestamp).getTime();
        }
        return sortDir === 'asc' ? av - bv : bv - av;
      });
  }, [calls, query, levelFilter, sortBy, sortDir]);

  function toggleSort(col) {
    if (sortBy === col) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(col);
      setSortDir('desc');
    }
  }

  function exportCsv() {
    const header = ['id', 'timestamp', 'callerLabel', 'channel', 'durationSec', 'riskScore', 'riskLevel'];
    const rows = filtered.map((c) => [
      c.id,
      c.timestamp,
      `"${String(c.callerLabel || '').replace(/"/g, '""')}"`,
      c.context?.callChannel || '',
      c.durationSec ? c.durationSec.toFixed(2) : '',
      c.risk?.score ?? '',
      c.risk?.level ?? '',
    ]);
    const csv = [header.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `voiceguard_session_${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  if (!calls || calls.length === 0) {
    return (
      <div className="text-sm text-slate-500 py-8 text-center">
        No calls analyzed yet this session.
      </div>
    );
  }

  const arrow = (col) => (sortBy === col ? (sortDir === 'asc' ? ' ↑' : ' ↓') : '');

  return (
    <div>
      {/* Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex flex-wrap items-center gap-1.5">
          {LEVELS.map((lvl) => (
            <button
              key={lvl}
              onClick={() => setLevelFilter(lvl)}
              className={`text-[11px] font-mono px-2.5 py-1 rounded-full border transition-colors ${
                levelFilter === lvl
                  ? 'bg-accent/15 text-accent border-accent/40'
                  : 'bg-panel2/60 text-slate-400 border-line hover:text-slate-200'
              }`}
            >
              {lvl}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter caller or channel…"
            className="bg-panel2 border border-line rounded-md px-2.5 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-accent/50 w-44 sm:w-52"
          />
          <button
            onClick={exportCsv}
            className="text-xs px-2.5 py-1 rounded-md bg-panel2 border border-line text-slate-300 hover:border-slate-500 transition-colors"
          >
            Export CSV
          </button>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-slate-500 border-b border-line select-none">
              <th className="py-2 pr-4 font-normal">Caller</th>
              <th className="py-2 pr-4 font-normal cursor-pointer hover:text-slate-300" onClick={() => toggleSort('timestamp')}>
                Time{arrow('timestamp')}
              </th>
              <th className="py-2 pr-4 font-normal cursor-pointer hover:text-slate-300" onClick={() => toggleSort('duration')}>
                Duration{arrow('duration')}
              </th>
              <th className="py-2 pr-4 font-normal">Channel</th>
              <th className="py-2 pr-4 font-normal cursor-pointer hover:text-slate-300" onClick={() => toggleSort('risk')}>
                Risk{arrow('risk')}
              </th>
              <th className="py-2 font-normal">Level</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((c) => {
              const isSelected = activeId === c.id;
              return (
                <tr
                  key={c.id}
                  onClick={() => onSelect && onSelect(c)}
                  className={`border-b border-line/50 cursor-pointer transition-colors ${
                    isSelected ? 'bg-accent/10' : 'hover:bg-panel2/70'
                  }`}
                >
                  <td className="py-2.5 pr-4 text-slate-200 flex items-center gap-2">
                    {isSelected && <span className="w-1.5 h-1.5 rounded-full bg-accent" />}
                    <span>{c.callerLabel}</span>
                  </td>
                  <td className="py-2.5 pr-4 text-slate-400 font-mono text-xs">{timeAgo(c.timestamp)}</td>
                  <td className="py-2.5 pr-4 text-slate-400 font-mono text-xs">
                    {c.durationSec ? `${c.durationSec.toFixed(1)}s` : '—'}
                  </td>
                  <td className="py-2.5 pr-4 text-slate-400 text-xs uppercase">{c.context?.callChannel || '—'}</td>
                  <td className="py-2.5 pr-4 font-mono tabular-nums font-medium" style={{ color: COLOR_HEX[c.risk.color] }}>
                    {c.risk.score}
                  </td>
                  <td className="py-2.5">
                    <span
                      className="text-[11px] font-mono px-2 py-0.5 rounded-full border"
                      style={{ color: COLOR_HEX[c.risk.color], borderColor: `${COLOR_HEX[c.risk.color]}55`, backgroundColor: `${COLOR_HEX[c.risk.color]}12` }}
                    >
                      {c.risk.level}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {filtered.length === 0 && (
        <div className="text-xs text-slate-500 py-5 text-center">No calls match your current filter.</div>
      )}
    </div>
  );
}
