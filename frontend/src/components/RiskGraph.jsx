import React from 'react';
import {
  ComposedChart, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, ReferenceDot, CartesianGrid
} from 'recharts';
import { CheckCircle, AlertOctagon, Info } from 'lucide-react';

// ── Centralized TracVitect semantic color palette ──
const PALETTE = {
  SAFE_GREEN:       '#22C55E',
  WET_BLUE:         '#3B82F6',
  DRYING_YELLOW:    '#EAB308',
  CRACK_ORANGE:     '#F97316',
  DAMAGE_RED:       '#EF4444',
  VISIBILITY_WHITE: '#D1D5DB',
};

const getRiskColor = (score) => {
  if (score >= 60) return PALETTE.DAMAGE_RED;
  if (score >= 30) return PALETTE.DRYING_YELLOW;
  return PALETTE.SAFE_GREEN;
};

const getEventColor = (type) => {
  if (!type) return PALETTE.SAFE_GREEN;
  const t = type.toLowerCase();
  if (t.includes('crack'))  return PALETTE.CRACK_ORANGE;
  if (t.includes('pothole') || t.includes('road damage') || t.includes('debris')) return PALETTE.DAMAGE_RED;
  if (t.includes('wet') || t.includes('damp')) return PALETTE.WET_BLUE;
  if (t.includes('drying')) return PALETTE.DRYING_YELLOW;
  return PALETTE.SAFE_GREEN;
};

const getEventIcon = (type, size = 10) => {
  const color = getEventColor(type);
  if (!type) return <CheckCircle size={size} style={{ color }} />;
  const t = type.toLowerCase();
  if (t.includes('pothole') || t.includes('road damage') || t.includes('debris'))
    return <AlertOctagon size={size} style={{ color }} />;
  return <Info size={size} style={{ color }} />;
};

const formatTime = (seconds) => {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  const ms = Math.floor((seconds % 1) * 100);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(2, '0')}`;
};

// Custom dot that colors each point by its risk value
const ColoredDot = (props) => {
  const { cx, cy, payload } = props;
  if (!cx || !cy) return null;
  const fill = getRiskColor(payload.risk);
  return <circle cx={cx} cy={cy} r={3} fill={fill} stroke="none" />;
};

// Custom tooltip
const GraphTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  const risk = payload[0]?.value ?? 0;
  const color = getRiskColor(risk);
  return (
    <div style={{ background: '#15161A', border: '1px solid #2A2B32', borderRadius: 8, padding: '8px 12px' }}>
      <p style={{ color: '#ADB5BD', fontSize: 11, marginBottom: 4 }}>{label}</p>
      <p style={{ color, fontSize: 13, fontWeight: 700 }}>{risk.toFixed(1)}% Risk</p>
    </div>
  );
};

const RiskGraph = ({ status, data, onEventClick }) => {
  if (status === 'empty' || status === 'loading') {
    return (
      <div className="bg-dark-card rounded-xl p-5 border border-dark-border flex flex-col h-full">
        <h3 className="text-xs font-semibold text-text-muted tracking-wider mb-4 flex items-center gap-2 uppercase">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
          </svg>
          Risk Over Time
        </h3>
        <div className="flex-1 w-full bg-dark-bg/50 rounded-lg animate-pulse flex items-center justify-center border border-dark-border/50">
          <span className="text-sm text-text-muted">Waiting for analysis...</span>
        </div>
        <div className="mt-6 flex flex-col gap-2">
          <h4 className="text-[10px] text-text-muted uppercase tracking-wider font-semibold">Events Timeline</h4>
          <div className="flex gap-2 animate-pulse overflow-hidden">
            {[1, 2, 3, 4].map(i => (
              <div key={i} className="h-16 flex-1 bg-dark-bg/50 rounded-lg border border-dark-border/50"></div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const graphData = data?.timeline?.map(item => ({
    time: formatTime(item.timestamp),
    risk: item.riskScore,
    color: getRiskColor(item.riskScore),
  })) || [];

  return (
    <div className="bg-dark-card rounded-xl p-5 border border-dark-border flex flex-col h-full">
      <h3 className="text-xs font-semibold text-text-muted tracking-wider mb-4 flex items-center gap-2 uppercase">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
          <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
        </svg>
        Risk Over Time
      </h3>

      <div className="flex-1 w-full h-[200px] min-h-[200px]">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={graphData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <defs>
              <linearGradient id="riskAreaGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%"  stopColor="#6B7280" stopOpacity={0.15} />
                <stop offset="95%" stopColor="#6B7280" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid vertical={false} stroke="#2A2B32" strokeOpacity={0.5} />
            <XAxis
              dataKey="time"
              stroke="#4B5563"
              fontSize={10}
              tickLine={false}
              axisLine={false}
              minTickGap={30}
              tick={{ fill: '#6B7280' }}
            />
            <YAxis
              stroke="#4B5563"
              fontSize={10}
              tickLine={false}
              axisLine={false}
              tickFormatter={(v) => `${v}%`}
              tick={{ fill: '#6B7280' }}
            />
            <Tooltip content={<GraphTooltip />} />

            {/* A single line with colored dots – each dot painted per risk level */}
            <Line
              type="monotone"
              dataKey="risk"
              stroke="#6B7280"
              strokeWidth={1.5}
              dot={<ColoredDot />}
              activeDot={{ r: 5, stroke: 'none' }}
              isAnimationActive={false}
            />

            {/* Event reference dots using semantic colors */}
            {data?.events?.map((ev, i) => (
              <ReferenceDot
                key={i}
                x={formatTime(ev.timestamp)}
                y={ev.riskScore ?? 50}
                r={5}
                fill={getEventColor(ev.type)}
                stroke="#0B0C10"
                strokeWidth={1.5}
              />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Events Timeline Cards */}
      <div className="mt-4 flex flex-col">
        <h4 className="text-[10px] text-text-muted uppercase tracking-wider font-semibold mb-3 flex items-center gap-2">
          <AlertOctagon size={12} className="text-accent-red" />
          Events Timeline
        </h4>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          {data?.events?.slice(0, 8).map((ev, i) => {
            const evColor = getEventColor(ev.type);
            return (
              <div
                key={i}
                onClick={() => onEventClick && onEventClick(ev.timestamp)}
                className="bg-dark-bg p-3 rounded-lg border cursor-pointer transition-colors group relative overflow-hidden"
                style={{ borderColor: `${evColor}40` }}
                onMouseEnter={e => e.currentTarget.style.borderColor = evColor}
                onMouseLeave={e => e.currentTarget.style.borderColor = `${evColor}40`}
              >
                <div className="flex justify-between items-start mb-1 relative z-10">
                  <span className="text-[10px] font-mono text-text-muted group-hover:text-text-main transition-colors flex items-center gap-1">
                    {getEventIcon(ev.type)}
                    {formatTime(ev.timestamp)}
                  </span>
                  <span className="text-[10px] font-medium" style={{ color: evColor }}>
                    {ev.severity}
                  </span>
                </div>
                <p className="text-xs text-text-main font-medium relative z-10">{ev.type}</p>
              </div>
            );
          })}
          {(!data?.events || data.events.length === 0) && (
            <div className="col-span-full text-center text-xs text-text-muted py-4">
              No significant events detected.
            </div>
          )}
        </div>
        <p className="text-center text-[10px] text-text-muted mt-3">
          Click on any event to jump to that moment in the video
        </p>
      </div>

      {/* Legend */}
      <div className="mt-4 flex items-center justify-center gap-5 text-[10px] font-medium text-text-muted flex-wrap">
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.SAFE_GREEN }}></span> Safe
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.WET_BLUE }}></span> Wet / Damp
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.DRYING_YELLOW }}></span> Drying
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.CRACK_ORANGE }}></span> Crack
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.DAMAGE_RED }}></span> Road Damage
        </span>
      </div>
    </div>
  );
};

export default RiskGraph;
