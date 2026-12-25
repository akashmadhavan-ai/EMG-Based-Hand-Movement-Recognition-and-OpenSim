import { useEffect, useState } from 'react';
import { Play, Pause, RotateCcw } from 'lucide-react';
import Arm26Viewer from './components/Arm26Viewer';

const API_BASE = 'http://127.0.0.1:8000';

export default function App() {
  const [payload, setPayload] = useState(null);
  const [selected, setSelected] = useState('M13');
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/arm26/top3`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to reach FastAPI backend');
        return res.json();
      })
      .then((json) => setPayload(json))
      .catch((err) => setError(err.message));
  }, []);

  const current = payload?.data?.[selected];
  const frames = current?.frames ?? [];
  const frame = frames[frameIdx] ?? null;

  useEffect(() => {
    if (!playing || frames.length === 0) return;
    const id = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % frames.length);
    }, 20); // 50 Hz matches OpenSim CSV time_s step (0.02 s)
    return () => clearInterval(id);
  }, [playing, frames.length]);

  const handleSelect = (mv) => {
    setSelected(mv);
    setFrameIdx(0);
  };

  return (
    <div style={{ fontFamily: 'system-ui, sans-serif', maxWidth: 1080, margin: '0 auto', padding: 24, color: '#0f172a' }}>
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 26 }}>MyoAudit — 3D Arm26 Viewer</h1>
          <p style={{ margin: '4px 0 0', color: '#475569' }}>
            Live OpenSim 4.6 forward-dynamics playback (0°–145° constrained, damped)
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          {(payload?.movements ?? ['M13', 'M14', 'M17']).map((mv) => (
            <button
              key={mv}
              onClick={() => handleSelect(mv)}
              style={{
                padding: '8px 14px',
                borderRadius: 8,
                border: '1px solid #cbd5e1',
                background: selected === mv ? '#1d4ed8' : '#ffffff',
                color: selected === mv ? '#ffffff' : '#0f172a',
                cursor: 'pointer',
                fontWeight: 600,
              }}
            >
              {mv}
            </button>
          ))}
        </div>
      </header>

      {error && (
        <div style={{ padding: 12, background: '#fee2e2', color: '#991b1b', borderRadius: 8, marginBottom: 16 }}>
          Error: {error}. Make sure uvicorn is running on port 8000.
        </div>
      )}

      <Arm26Viewer frame={frame} />

      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 16 }}>
        <button
          onClick={() => setPlaying((p) => !p)}
          style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '8px 14px', borderRadius: 8, border: 'none', background: '#0f172a', color: '#fff', cursor: 'pointer' }}
        >
          {playing ? <Pause size={16} /> : <Play size={16} />}
          {playing ? 'Pause' : 'Play'}
        </button>
        <button
          onClick={() => setFrameIdx(0)}
          style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '8px 12px', borderRadius: 8, border: '1px solid #cbd5e1', background: '#fff', cursor: 'pointer' }}
        >
          <RotateCcw size={16} />
          Reset
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(frames.length - 1, 0)}
          value={frameIdx}
          onChange={(e) => setFrameIdx(Number(e.target.value))}
          style={{ flex: 1 }}
        />
        <span style={{ fontVariantNumeric: 'tabular-nums', minWidth: 72, textAlign: 'right' }}>
          {(frame?.time_s ?? 0).toFixed(2)} s
        </span>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginTop: 20 }}>
        <StatCard label="Movement" value={current?.label ?? selected} />
        <StatCard label="Elbow Angle" value={`${(frame?.elbow_angle_deg ?? 0).toFixed(1)}°`} />
        <StatCard label="BIClong Force" value={`${(frame?.bic_long_force_N ?? 0).toFixed(1)} N`} color="#2563eb" />
        <StatCard label="TRIlong Force" value={`${(frame?.tri_long_force_N ?? 0).toFixed(1)} N`} color="#059669" />
      </div>
    </div>
  );
}

function StatCard({ label, value, color = '#0f172a' }) {
  return (
    <div style={{ padding: 14, borderRadius: 10, border: '1px solid #e2e8f0', background: '#f8fafc' }}>
      <div style={{ fontSize: 12, color: '#64748b', marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700, color, fontVariantNumeric: 'tabular-nums' }}>{value}</div>
    </div>
  );
}
