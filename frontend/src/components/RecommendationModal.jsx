import React, { useEffect, useState } from 'react';
import { X, AlertCircle, ChevronDown, ChevronUp, Droplets, Target, Eye, AlertOctagon, CheckCircle, Info } from 'lucide-react';

// ── Centralized TracVitect semantic color palette ──
const PALETTE = {
  SAFE_GREEN:       '#22C55E',
  WET_BLUE:         '#3B82F6',
  DRYING_YELLOW:    '#EAB308',
  CRACK_ORANGE:     '#F97316',
  DAMAGE_RED:       '#EF4444',
};

/**
 * Derive a semantic color from the recommendation's severity and/or category/action text.
 * Does NOT use session weather — only uses the rec data itself.
 */
const getRecColor = (rec) => {
  const severity = (rec.severity || '').toLowerCase();
  const action   = (rec.action   || '').toLowerCase();
  const reason   = (rec.reason   || '').toLowerCase();
  const combined = action + ' ' + reason;

  if (severity === 'critical') return PALETTE.DAMAGE_RED;
  if (combined.includes('pothole') || combined.includes('road damage') || combined.includes('debris'))
    return PALETTE.DAMAGE_RED;
  if (combined.includes('crack') || combined.includes('surface degradation'))
    return PALETTE.CRACK_ORANGE;
  if (combined.includes('wet') || combined.includes('damp') || combined.includes('moisture') || combined.includes('intermediate') || combined.includes('rain'))
    return PALETTE.WET_BLUE;
  if (combined.includes('drying') || combined.includes('temperature'))
    return PALETTE.DRYING_YELLOW;
  if (severity === 'high') return PALETTE.CRACK_ORANGE;
  if (severity === 'medium' || severity === 'moderate') return PALETTE.DRYING_YELLOW;
  return PALETTE.SAFE_GREEN;
};

const getRecIcon = (rec, size = 16) => {
  const color = getRecColor(rec);
  const severity = (rec.severity || '').toLowerCase();
  const action   = (rec.action   || '').toLowerCase();
  const reason   = (rec.reason   || '').toLowerCase();
  const combined = action + ' ' + reason;

  if (severity === 'critical' || combined.includes('pothole') || combined.includes('road damage'))
    return <AlertOctagon size={size} style={{ color }} />;
  if (combined.includes('wet') || combined.includes('damp') || combined.includes('rain'))
    return <Droplets size={size} style={{ color }} />;
  if (combined.includes('crack') || combined.includes('sector') || combined.includes('line'))
    return <Target size={size} style={{ color }} />;
  if (severity === 'high')
    return <AlertCircle size={size} style={{ color }} />;
  return <Eye size={size} style={{ color }} />;
};

const RecommendationModal = ({ isOpen, onClose, status, data }) => {
  const [expandedId, setExpandedId] = useState(null);

  const recs = (data?.recommendations ?? []).map((r, i) => ({
    ...r,
    id: i,
    color: getRecColor(r),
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
        className="bg-dark-card border border-dark-border rounded-2xl w-full max-w-2xl shadow-2xl flex flex-col max-h-[85vh] animate-in slide-in-from-bottom-4 duration-300"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-dark-border bg-dark-bg/50">
          <div>
            <h2 className="text-lg font-semibold text-text-main flex items-center gap-2">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
              </svg>
              AI Recommendations
            </h2>
            <p className="text-sm text-text-muted mt-1">
              Strategic insights based on formation lap analysis.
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
        <div className="p-6 overflow-y-auto custom-scrollbar">
          {status === 'empty' || status === 'loading' ? (
            <div className="space-y-4">
              {[1, 2, 3, 4].map(i => (
                <div key={i} className="h-20 bg-dark-bg/50 rounded-xl border border-dark-border/50 animate-pulse"></div>
              ))}
            </div>
          ) : recs.length === 0 ? (
            <div className="text-center text-text-muted text-sm py-10">
              No recommendations generated for this session.
            </div>
          ) : (
            <div className="space-y-4">
              {recs.map((rec) => (
                <div
                  key={rec.id}
                  className="bg-dark-bg rounded-xl overflow-hidden transition-all duration-200 cursor-pointer border"
                  style={{ borderColor: `${rec.color}30` }}
                  onMouseEnter={e => e.currentTarget.style.borderColor = `${rec.color}80`}
                  onMouseLeave={e => e.currentTarget.style.borderColor = `${rec.color}30`}
                  onClick={() => setExpandedId(expandedId === rec.id ? null : rec.id)}
                >
                  <div className="p-4 flex items-center justify-between">
                    <div className="flex items-center gap-4">
                      <div
                        className="w-10 h-10 rounded-full border border-dark-border flex items-center justify-center shadow-sm flex-shrink-0"
                        style={{ backgroundColor: `${rec.color}15` }}
                      >
                        {getRecIcon(rec)}
                      </div>
                      <div>
                        <h4 className="text-sm font-medium text-text-main">{rec.action}</h4>
                        <p className="text-xs text-text-muted mt-0.5">{rec.reason}</p>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 ml-3 flex-shrink-0">
                      {rec.severity && (
                        <span
                          className="text-[10px] font-semibold uppercase tracking-wide px-2 py-0.5 rounded-full"
                          style={{ color: rec.color, backgroundColor: `${rec.color}20` }}
                        >
                          {rec.severity}
                        </span>
                      )}
                      <span className="text-text-muted">
                        {expandedId === rec.id ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
                      </span>
                    </div>
                  </div>

                  {expandedId === rec.id && (
                    <div className="px-4 pb-4 pt-2 border-t border-dark-border/50 bg-dark-card/30">
                      <p className="text-sm text-text-muted leading-relaxed">
                        <strong className="text-text-main">AI Reasoning: </strong>
                        {rec.source || 'Groq Llama analysis on track conditions.'}
                      </p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default RecommendationModal;
