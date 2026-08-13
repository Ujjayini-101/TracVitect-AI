import React from 'react';
import { Download, Activity, FileText, LayoutDashboard, Target, X, Info } from 'lucide-react';
import toast from 'react-hot-toast';
import logo from '../assets/logo.png';
import sidebarImage from '../assets/Sidebar-Image.png';
import { API_BASE_URL } from '../services/api';

const Sidebar = ({ analysisData, openModal, isOpen, onClose }) => {
  const handleDownload = () => {
    if (analysisData?.processedVideo) {
      window.open(analysisData.processedVideo.startsWith('http') ? analysisData.processedVideo : `${API_BASE_URL}/${analysisData.processedVideo}`, '_blank');
    } else {
      toast("Analysis must be completed first.", { icon: 'ℹ️', style: { background: '#15161A', color: '#fff' } });
    }
  };

  const handleReports = async () => {
    if (!analysisData?.report) {
      toast("Report has not been generated yet. Analysis must be completed first.", { icon: 'ℹ️', style: { background: '#15161A', color: '#fff' } });
      return;
    }
    const reportPath = analysisData.report.startsWith('/') ? analysisData.report : `/${analysisData.report}`;
    const reportUrl = analysisData.report.startsWith('http') ? analysisData.report : `${API_BASE_URL}${reportPath}`;
    try {
      const response = await fetch(reportUrl);
      if (!response.ok) throw new Error('Network response was not ok');
      const blob = await response.blob();
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = blobUrl;
      const trackName = analysisData?.session?.track ? analysisData.session.track.replace(/[^a-zA-Z0-9]/g, '_') : 'Track';
      const sessionName = analysisData?.session?.sessionName ? analysisData.session.sessionName.replace(/[^a-zA-Z0-9]/g, '_') : 'Session';
      a.download = `TracVitect_AI_${trackName}_${sessionName}.pdf`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(blobUrl);
    } catch (error) {
      toast("Failed to download PDF report.", { icon: '⚠️', style: { background: '#15161A', color: '#fff' } });
    }
  };

  return (
    <>
      {/* Mobile Backdrop */}
      <div 
        className={`fixed inset-0 bg-black/60 backdrop-blur-sm z-40 lg:hidden transition-opacity duration-300 ${isOpen ? 'opacity-100' : 'opacity-0 pointer-events-none'}`}
        onClick={onClose}
      />
      
      <aside className={`fixed inset-y-0 left-0 z-50 w-64 bg-dark-bg border-r border-dark-border h-full flex flex-col pt-8 lg:pt-6 pb-4 transform transition-transform duration-300 ease-in-out lg:static lg:translate-x-0 ${isOpen ? 'translate-x-0' : '-translate-x-full'}`}>
        <button 
          onClick={onClose}
          className="absolute right-2 top-2 lg:hidden p-1.5 text-text-muted hover:text-white hover:bg-dark-border rounded-lg transition-colors z-50"
        >
          <X size={20} />
        </button>
      <div className="px-2 border-b border-white/7 pb-1 relative">
        <div className="-mt-2 lg:-mt-4 flex items-center gap-1">

          <img
            src={logo}
            alt="TracVitect"
            className="w-20 h-auto"
          />

          <div>
            <h1 className="text-xl font-black tracking-tight">
              <span className="text-white">
                TRAC
              </span>

              <span className="text-accent-red">
                VI
              </span>

              <span className="text-white">
                TECT
              </span>

              <span className= "text-accent-red ml-1">
                AI
              </span>
            </h1>
          </div>

        </div>
      </div>

      <nav className="flex-1 px-4 space-y-1 mt-3">
        <button className="w-full flex items-center gap-3 px-4 py-3 bg-accent-red/10 text-accent-red rounded-xl font-medium transition-colors">
          <LayoutDashboard size={20} />
          <span>Dashboard</span>
        </button>

        <button onClick={handleDownload} className="w-full flex items-center gap-3 px-4 py-3 text-text-muted hover:text-text-main hover:bg-dark-card rounded-xl font-medium transition-colors">
          <Download size={20} />
          <span>Download Analysis</span>
        </button>

        <button onClick={() => openModal('lapPrediction')} className="w-full flex items-center gap-3 px-4 py-3 text-text-muted hover:text-text-main hover:bg-dark-card rounded-xl font-medium transition-colors">
          <Target size={20} />
          <span>Lap Prediction</span>
        </button>

        <button onClick={() => openModal('recommendations')} className="w-full flex items-center gap-3 px-4 py-3 text-text-muted hover:text-text-main hover:bg-dark-card rounded-xl font-medium transition-colors">
          <Activity size={20} />
          <span>Recommendations</span>
        </button>

        <button onClick={handleReports} className="w-full flex items-center gap-3 px-4 py-3 text-text-muted hover:text-text-main hover:bg-dark-card rounded-xl font-medium transition-colors">
          <FileText size={20} />
          <span>Reports</span>
        </button>

        {/* Session Log */}
        <div className="mt-4 mb-4 mx-2 bg-dark-card rounded-xl p-4 animated-red-border">
          <h3 className="text-xs font-semibold text-text-muted tracking-wider uppercase mb-3 flex items-center gap-2">
             <Info size={14} className="text-accent-blue" />
             Session Log
          </h3>
          
          {!analysisData ? (
             <div className="text-sm text-text-muted text-center py-4">Awaiting session</div>
          ) : (
            <div className="space-y-3">
              <div>
                <span className="block text-[10px] text-text-muted uppercase">Track</span>
                <span className="block text-sm font-medium text-white">{analysisData.session?.track || '---'}</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Session</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.sessionName || '---'}</span>
                </div>
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Date</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.date || '---'}</span>
                </div>
              </div>
              <div>
                <span className="block text-[10px] text-text-muted uppercase">Weather</span>
                <span className="block text-sm font-medium text-white">{analysisData.session?.condition || analysisData.weather?.condition || '---'}</span>
              </div>
              <div className="grid grid-cols-2 gap-2 pt-2 border-t border-dark-border/50">
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Track Temp</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.trackTemp || '--'}°C</span>
                </div>
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Humidity</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.humidity || '--'}%</span>
                </div>
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Air Temp</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.airTemp || '--'}°C</span>
                </div>
                <div>
                  <span className="block text-[10px] text-text-muted uppercase">Wind</span>
                  <span className="block text-sm font-medium text-white">{analysisData.session?.wind || '--'} km/h</span>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="-mx-4 -mt-4">
          <img src={sidebarImage} alt="F1 Car" className="w-full object-cover rounded-xl opacity-80 mix-blend-lighten" />
        </div>
      </nav>
    </aside>
    </>
  );
};

export default Sidebar;
