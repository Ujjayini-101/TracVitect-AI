import React, { useEffect } from 'react';
import { X } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, ReferenceLine } from 'recharts';

// ── Centralized TracVitect semantic color palette ──
const PALETTE = {
  SAFE_GREEN:       '#22C55E',
  WET_BLUE:         '#3B82F6',
  DRYING_YELLOW:    '#EAB308',
  CRACK_ORANGE:     '#F97316',
  DAMAGE_RED:       '#EF4444',
};

/**
 * Maps the backend futureLapPrediction condition/projectedRisk to a semantic color.
 * Backend conditions: "Safe", "Moderate Risk", "High Risk"
 * (If the backend ever sends Wet/Damp/Crack etc. those are also handled.)
 */
const getPredictionColor = (condition, projectedRisk) => {
  if (!condition) {
    // Fall back to risk-severity coloring
    if (projectedRisk >= 60) return PALETTE.DAMAGE_RED;
    if (projectedRisk >= 30) return PALETTE.DRYING_YELLOW;
    return PALETTE.SAFE_GREEN;
  }
  const c = condition.toLowerCase();
  if (c === 'safe')                                return PALETTE.SAFE_GREEN;
  if (c === 'high risk')                           return PALETTE.DAMAGE_RED;
  if (c === 'moderate risk')                       return PALETTE.DRYING_YELLOW;
  if (c.includes('wet') || c.includes('damp'))     return PALETTE.WET_BLUE;
  if (c.includes('drying'))                        return PALETTE.DRYING_YELLOW;
  if (c.includes('crack'))                         return PALETTE.CRACK_ORANGE;
  if (c.includes('damage') || c.includes('pothole')) return PALETTE.DAMAGE_RED;
  // numeric-style fallback
  if (projectedRisk >= 60) return PALETTE.DAMAGE_RED;
  if (projectedRisk >= 30) return PALETTE.DRYING_YELLOW;
  return PALETTE.SAFE_GREEN;
};

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  const entry = payload[0].payload;
  return (
    <div style={{
      background: '#15161A',
      border: '1px solid #2A2B32',
      borderRadius: 8,
      padding: '10px 14px',
      minWidth: 140,
    }}>
      <p style={{ color: '#F8F9FA', fontWeight: 600, marginBottom: 4, fontSize: 13 }}>
        Lap {label}
      </p>
      <p style={{ color: entry.color, fontWeight: 700, fontSize: 14, marginBottom: 4 }}>
        Risk: {entry.risk}%
      </p>
      {entry.condition && (
        <p style={{ color: entry.color, fontSize: 11, marginBottom: 2 }}>{entry.condition}</p>
      )}
      {entry.details && (
        <p style={{ color: '#ADB5BD', fontSize: 11, lineHeight: 1.4 }}>{entry.details}</p>
      )}
    </div>
  );
};

const LapPredictionModal = ({ isOpen, onClose, status, data }) => {
  const chartData = (data?.futureLapPrediction ?? []).map((lap) => ({
    name: lap.lap,
    risk: lap.projectedRisk,
    color: getPredictionColor(lap.condition, lap.projectedRisk),
    condition: lap.condition,
    details: lap.details,
  }));

  useEffect(() => {
    const handleEsc = (e) => { if (e.key === 'Escape') onClose(); };
    if (isOpen) window.addEventListener('keydown', handleEsc);
    return () => window.removeEventListener('keydown', handleEsc);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center p-4 pt-20 bg-black/60 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="bg-dark-card border border-dark-border rounded-2xl w-full max-w-3xl shadow-2xl flex flex-col overflow-hidden animate-in fade-in zoom-in-95 duration-200"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-dark-border bg-dark-bg/50">
          <div>
            <h2 className="text-lg font-semibold text-text-main flex items-center gap-2">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
              </svg>
              Future Lap Prediction Analysis
            </h2>
            <p className="text-sm text-text-muted mt-1">
              AI forecasted risk levels for upcoming laps based on track evolution.
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-2 text-text-muted hover:text-white hover:bg-dark-border rounded-lg transition-colors"
          >
            <X size={20} />
          </button>
        </div>

        {/* Body */}
        <div className="p-8">
          {status === 'empty' || status === 'loading' ? (
            <div className="h-64 flex items-center justify-center flex-col gap-4 text-text-muted animate-pulse">
              <div className="w-16 h-16 border-4 border-dark-border border-t-accent-red rounded-full animate-spin"></div>
              <p>Awaiting video processing to generate lap predictions...</p>
            </div>
          ) : chartData.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-text-muted text-sm">
              No lap prediction data available.
            </div>
          ) : (
            <>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    margin={{ top: 20, right: 30, left: 0, bottom: 20 }}
                    barCategoryGap="20%"
                  >
                    <XAxis
                      dataKey="name"
                      stroke="#4B5563"
                      tick={{ fill: '#ADB5BD', fontSize: 13 }}
                      tickLine={false}
                      axisLine={false}
                      dy={8}
                    />
                    <YAxis
                      stroke="#4B5563"
                      tick={{ fill: '#ADB5BD', fontSize: 13 }}
                      tickLine={false}
                      axisLine={false}
                      tickFormatter={(v) => `${v}%`}
                    />
                    <Tooltip cursor={{ fill: '#2A2B32', opacity: 0.4 }} content={<CustomTooltip />} />
                    <ReferenceLine y={60} stroke="#EF4444" strokeDasharray="4 4" strokeOpacity={0.4} />
                    <ReferenceLine y={30} stroke="#EAB308" strokeDasharray="4 4" strokeOpacity={0.4} />
                    <Bar dataKey="risk" radius={[6, 6, 0, 0]} maxBarSize={60}>
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Summary row */}
              <div className="flex justify-around mt-4 pt-5 border-t border-dark-border">
                {chartData.map((lap, i) => (
                  <div key={i} className="text-center">
                    <span className="block text-base font-bold" style={{ color: lap.color }}>
                      {lap.risk}%
                    </span>
                    <span className="block text-xs text-text-muted mt-0.5">{lap.name}</span>
                    {lap.condition && (
                      <span className="block text-[10px] mt-0.5" style={{ color: lap.color }}>
                        {lap.condition}
                      </span>
                    )}
                  </div>
                ))}
              </div>

              {/* Color legend */}
              <div className="flex justify-center gap-6 mt-4 text-[10px] text-text-muted flex-wrap">
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PALETTE.SAFE_GREEN }}></span> Safe
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PALETTE.DRYING_YELLOW }}></span> Moderate Risk
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PALETTE.DAMAGE_RED }}></span> High Risk
                </span>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default LapPredictionModal;
