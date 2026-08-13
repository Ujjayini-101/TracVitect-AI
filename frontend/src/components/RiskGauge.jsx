import React from 'react';
import { CircularProgressbar, buildStyles } from 'react-circular-progressbar';
import 'react-circular-progressbar/dist/styles.css';

// ── Centralized TracVitect semantic color palette ──
const PALETTE = {
  SAFE_GREEN:       '#22C55E',  // green-500
  WET_BLUE:         '#3B82F6',  // blue-500
  DRYING_YELLOW:    '#EAB308',  // yellow-500
  CRACK_ORANGE:     '#F97316',  // orange-500
  DAMAGE_RED:       '#EF4444',  // red-500
  VISIBILITY_WHITE: '#D1D5DB',  // gray-300
};

const getRiskLevel = (score) => {
  if (score >= 60) return { label: 'HIGH RISK',     color: PALETTE.DAMAGE_RED,    gaugeColor: PALETTE.DAMAGE_RED };
  if (score >= 30) return { label: 'MODERATE RISK', color: PALETTE.DRYING_YELLOW, gaugeColor: PALETTE.DRYING_YELLOW };
  return               { label: 'LOW RISK',         color: PALETTE.SAFE_GREEN,    gaugeColor: PALETTE.SAFE_GREEN };
};

const RiskGauge = ({ status, data }) => {
  if (status === 'empty' || status === 'loading') {
    return (
      <div className="bg-dark-card rounded-xl p-5 border border-dark-border h-full flex flex-col">
        <h3 className="text-xs font-semibold text-text-muted tracking-wider mb-6 flex items-center gap-2 uppercase">
          <span className="w-3 h-3 rounded-full bg-gray-600 animate-pulse"></span>
          Current Risk Score
        </h3>
        <div className="flex-1 flex flex-col items-center justify-center opacity-30">
          <div className="w-32 h-32 rounded-full border-8 border-dark-border flex items-center justify-center">
            <span className="text-text-muted text-sm font-medium">Waiting...</span>
          </div>
        </div>
      </div>
    );
  }

  const score = data?.currentRiskScore || 0;
  const { label, color, gaugeColor } = getRiskLevel(score);

  return (
    <div className="bg-dark-card rounded-xl p-5 border border-dark-border h-full flex flex-col">
      <h3 className="text-xs font-semibold text-text-muted tracking-wider mb-4 flex items-center gap-2 uppercase">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
          <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
        </svg>
        Current Risk Score
      </h3>

      <div className="flex-1 flex flex-col md:flex-row items-center gap-4 justify-between">
        {/* Circular gauge */}
        <div className="w-36 h-36 relative shrink-0">
          <CircularProgressbar
            value={score}
            text={`${score}%`}
            strokeWidth={10}
            styles={buildStyles({
              textSize: '22px',
              pathColor: gaugeColor,
              textColor: '#F8F9FA',
              trailColor: '#2A2B32',
              strokeLinecap: 'round',
            })}
          />
          <div className="absolute bottom-5 left-0 right-0 text-center pointer-events-none">
            <span
              className="text-[9px] font-bold uppercase tracking-widest px-2 py-0.5 rounded-full"
              style={{ color, backgroundColor: `${color}20` }}
            >
              {label}
            </span>
          </div>
        </div>

        {/* Breakdown rows */}
        <div className="flex-1 w-full space-y-3">
          {/* Wetness → BLUE */}
          <div className="flex items-center justify-between text-sm">
            <div className="flex items-center gap-2 text-text-muted">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: PALETTE.WET_BLUE }}></span>
              Wetness Risk
            </div>
            <span className="font-mono text-text-main font-medium">
              {Math.round(data?.riskBreakdown?.wetness || 0)}%
            </span>
          </div>

          {/* Cracks → ORANGE */}
          <div className="flex items-center justify-between text-sm">
            <div className="flex items-center gap-2 text-text-muted">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: PALETTE.CRACK_ORANGE }}></span>
              Cracks
            </div>
            <span className="font-mono text-text-main font-medium">
              {Math.round(data?.riskBreakdown?.cracks || 0)}%
            </span>
          </div>

          {/* Visibility → WHITE/LIGHT GRAY */}
          <div className="flex items-center justify-between text-sm">
            <div className="flex items-center gap-2 text-text-muted">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: PALETTE.VISIBILITY_WHITE }}></span>
              Visibility
            </div>
            <span className="font-mono text-text-main font-medium">
              {Math.round(data?.riskBreakdown?.visibility || 0)}%
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default RiskGauge;
