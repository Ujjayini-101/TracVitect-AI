import React, { useState, useEffect, useRef } from 'react';
import { Cloud, ThermometerSun, Droplets, Wind, Eye, Info, RefreshCw, UploadCloud, Menu } from 'lucide-react';
import Sidebar from '../components/Sidebar';
import VideoPlayer from '../components/VideoPlayer';
import RiskGauge from '../components/RiskGauge';
import RiskGraph from '../components/RiskGraph';
import LapPredictionModal from '../components/LapPredictionModal';
import RecommendationModal from '../components/RecommendationModal';
import SessionInfoModal from '../components/SessionInfoModal';
import { uploadVideo } from '../services/api';
import toast from 'react-hot-toast';

const Dashboard = () => {
  const [status, setStatus] = useState('empty'); // 'empty', 'loading', 'loaded'
  const [analysisData, setAnalysisData] = useState(null);
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [activeModal, setActiveModal] = useState(null); // 'lapPrediction' | 'recommendations' | null
  const [selectedFile, setSelectedFile] = useState(null);
  const [isSessionModalOpen, setIsSessionModalOpen] = useState(false);
  const videoRef = useRef(null);

  const handleVideoSelected = (file) => {
    setSelectedFile(file);
    setIsSessionModalOpen(true);
  };

  const handleSessionSubmit = async (sessionData) => {
    setIsSessionModalOpen(false);
    setStatus('loading');
    try {
      // Backend expects synchronous JSON back directly
      const result = await uploadVideo(selectedFile, sessionData);
      setAnalysisData(result.data || result);
      setStatus('loaded');
      toast.success('Analysis complete!', { style: { background: '#2A9D8F', color: '#fff' }});
    } catch (e) {
      setStatus('empty');
      setSelectedFile(null);
      toast.error('Analysis failed: ' + e.message);
    }
  };

  const handleNewAnalysis = () => {
    setStatus('empty');
    setAnalysisData(null);
    setSelectedFile(null);
    setIsSessionModalOpen(false);
  };

  return (
    <div className="flex h-screen w-full bg-dark-bg overflow-hidden text-text-main font-sans">
      <Sidebar analysisData={analysisData} openModal={setActiveModal} isOpen={isSidebarOpen} onClose={() => setIsSidebarOpen(false)} />

      <main className="flex-1 flex flex-col min-w-0 overflow-y-auto custom-scrollbar">
        
        {/* TopBar Area inside Dashboard to avoid extra files */}
        <header className="px-8 py-5 border-b border-dark-border bg-dark-bg/80 backdrop-blur-md flex items-center justify-between sticky top-0 z-30">
          <div className="flex items-center gap-4">
            <button 
              onClick={() => setIsSidebarOpen(true)}
              className="lg:hidden p-2 -ml-2 text-text-muted hover:text-white hover:bg-dark-card rounded-lg transition-colors"
            >
              <Menu size={24} />
            </button>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-white">Track Condition Analysis</h1>
              <p className="text-sm text-text-muted mt-1 hidden sm:block">Analyze track conditions & get intelligent race insights recommendation</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            {status === 'loaded' ? (
              <div className="flex items-center gap-2 px-3 py-1.5 bg-dark-card border border-dark-border rounded-lg text-xs font-medium text-text-muted">
                <Cloud size={14} className="text-text-muted" />
                <div>
                  <span className="text-accent-green block">Video Processed</span>
                  <span>Duration: 01:24.36</span>
                </div>
              </div>
            ) : (
               <div className="flex items-center gap-2 px-3 py-1.5 bg-dark-card border border-dark-border rounded-lg text-xs font-medium text-text-muted">
                 <UploadCloud size={14} className="text-text-muted" />
                 <span>Awaiting Video</span>
               </div>
            )}
            <button 
              onClick={handleNewAnalysis}
              className="flex items-center gap-2 px-4 py-2 bg-dark-card hover:bg-gray-800 border border-dark-border rounded-lg text-sm font-medium transition-colors"
            >
              <RefreshCw
  size={14}
  className={status === 'loading' ? 'animate-spin' : ''}
/>
              New Analysis
            </button>
          </div>
        </header>

        <div className="flex-1 p-8">
          <div className="grid grid-cols-1 lg:grid-cols-3 xl:grid-cols-4 gap-6 h-full">
            
            {/* Left/Middle Column (Video & Risk Graph) */}
            <div className="lg:col-span-2 xl:col-span-3 flex flex-col gap-6">
              
              <div className="h-112.5">
                <VideoPlayer ref={videoRef} onVideoSelected={handleVideoSelected} videoUrl={analysisData?.processedVideo} isProcessing={status === 'loading'} />
              </div>
              
              <div className="flex-1 min-h-75">
                <RiskGraph status={status} data={analysisData} onEventClick={(time) => videoRef.current?.seekTo(time)} />
              </div>

            </div>

            {/* Right Column (Widgets) */}
            <div className="flex flex-col gap-6">
              
              <div className="h-65">
                <RiskGauge status={status} data={analysisData} />
              </div>

              {/* Mini Lap Prediction (Inline component for dashboard) */}
              <div 
                className="bg-dark-card rounded-xl p-5 border border-dark-border flex flex-col cursor-pointer hover:border-gray-600 transition-colors group" 
                onClick={() => setActiveModal('lapPrediction')}
              >
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-xs font-semibold text-text-muted tracking-wider flex items-center gap-2 uppercase">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
                      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
                    </svg>
                    Future Lap Prediction
                  </h3>
                  <span className="text-[10px] text-text-muted group-hover:text-accent-blue transition-colors">Expand &rarr;</span>
                </div>

                <div className="h-36 bg-dark-bg/40 border border-dark-border/40 rounded-lg p-3 relative flex flex-col justify-end">
                  {status === 'empty' || status === 'loading' ? (
                    <div className="h-full flex items-end justify-around gap-4 px-2">
                      {[
                        { lap: '+1', height: '30%' },
                        { lap: '+2', height: '50%' },
                        { lap: '+3', height: '70%' }
                      ].map((item, i) => (
                        <div key={i} className="flex-1 max-w-12 h-full flex flex-col items-center justify-end">
                          <span className="text-[10px] text-text-muted/40 mb-1">--%</span>
                          <div 
                            className="w-full bg-dark-border/50 rounded-t-sm animate-pulse" 
                            style={{ height: item.height }}
                          ></div>
                          <span className="text-xs font-mono text-text-muted/60 mt-1.5">{item.lap}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="h-full flex items-end justify-around gap-4 px-2 relative">
                      {analysisData?.futureLapPrediction?.map((pred, i) => {
                        let color = '#22C55E'; // Safe default
                        const cond = (pred.condition || '').toLowerCase();
                        if (cond === 'high risk' || cond.includes('damage') || cond.includes('pothole')) color = '#EF4444';
                        else if (cond === 'moderate risk' || cond.includes('drying') || cond.includes('damp')) color = '#EAB308';
                        else if (cond === 'safe') color = '#22C55E';
                        else if (pred.projectedRisk >= 60) color = '#EF4444';
                        else if (pred.projectedRisk >= 30) color = '#EAB308';

                        const riskPct = Math.round(pred.projectedRisk ?? 0);

                        return (
                          <div key={i} className="flex-1 max-w-12 h-full flex flex-col items-center justify-end">
                            <span className="text-[10px] font-bold mb-1" style={{ color }}>
                              {riskPct}%
                            </span>
                            <div 
                              className="w-full rounded-t-sm transition-all duration-300 shadow-sm"
                              style={{ 
                                height: `${Math.max(8, Math.min(100, riskPct))}%`, 
                                backgroundColor: color 
                              }}
                            />
                            <span className="text-xs font-mono text-text-muted mt-1.5">
                              {pred.lap}
                            </span>
                          </div>
                        );
                      }) || (
                        <div className="text-text-muted text-xs m-auto">No prediction data</div>
                      )}
                      
                      <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 bg-black/40 backdrop-blur-[1px] transition-all rounded-lg">
                        <span className="text-xs font-medium bg-dark-card px-2.5 py-1 rounded-md border border-dark-border text-white shadow-lg">
                          View Detailed Modal
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Mini Recommendations List */}
              <div className="bg-dark-card rounded-xl p-5 border border-dark-border flex-1 min-h-55 flex flex-col">
                 <div className="flex items-center justify-between mb-4">
                   <h3 className="text-xs font-semibold text-text-muted tracking-wider flex items-center gap-2 uppercase">
                     <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent-red">
                       <circle cx="12" cy="12" r="10"></circle>
                       <line x1="12" y1="16" x2="12" y2="12"></line>
                       <line x1="12" y1="8" x2="12.01" y2="8"></line>
                     </svg>
                     AI Recommendations
                   </h3>
                   <button onClick={() => setActiveModal('recommendations')} className="text-xs text-accent-blue hover:text-white transition-colors">View All</button>
                 </div>
                 {status === 'empty' || status === 'loading' ? (
                   <div className="flex flex-col gap-3">
                     {[1, 2, 3].map(i => (
                       <div key={i} className="h-12 bg-dark-border/50 rounded-lg animate-pulse"></div>
                     ))}
                   </div>
                 ) : (
                   <div className="flex flex-col gap-3 overflow-hidden">
                     {analysisData?.recommendations?.slice(0, 3).map((rec, i) => (
                       <div key={i} className="flex items-center gap-3 p-2 rounded-lg hover:bg-dark-bg cursor-pointer transition-colors" onClick={() => setActiveModal('recommendations')}>
                         <Info size={14} className={
                            rec.severity === 'Critical' ? 'text-accent-red' :
                            rec.severity === 'High' ? 'text-accent-orange' : 'text-accent-blue'
                         } />
                         <div className="truncate">
                           <p className="text-xs font-medium text-text-main truncate">{rec.action}</p>
                           <p className="text-[10px] text-text-muted truncate">{rec.reason}</p>
                         </div>
                       </div>
                     ))}
                   </div>
                 )}
              </div>

            </div>
          </div>
        </div>

        {/* Bottom Session Info Bar */}
        <footer className="mt-auto border-t border-dark-border bg-dark-card py-4 px-8 flex items-center justify-between text-sm flex-wrap gap-4">
          <div className="flex items-center gap-8">
            <div className="flex items-center gap-2">
              <Info size={16} className="text-text-muted" />
              <span className="text-text-muted">Track:</span>
              <span className="font-medium">{status === 'loaded' ? analysisData?.session?.track : '---'}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-text-muted">Session:</span>
              <span className="font-medium">{status === 'loaded' ? analysisData?.session?.sessionName : '---'}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-text-muted">Date:</span>
              <span className="font-medium text-text-muted">{status === 'loaded' ? analysisData?.session?.date : '---'}</span>
            </div>
          </div>

          <div className="flex items-center gap-8">
            <div className="flex items-center gap-2">
              <ThermometerSun size={16} className="text-text-muted" />
              <div className="flex flex-col">
                 <span className="text-[10px] text-text-muted uppercase leading-none">Air Temp</span>
                 <span className="font-medium">{status === 'loaded' ? `${analysisData?.session?.airTemp}°C` : '--°C'}</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <ThermometerSun size={16} className="text-text-muted" />
              <div className="flex flex-col">
                 <span className="text-[10px] text-text-muted uppercase leading-none">Track Temp</span>
                 <span className="font-medium">{status === 'loaded' ? `${analysisData?.session?.trackTemp}°C` : '--°C'}</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Droplets size={16} className="text-text-muted" />
              <div className="flex flex-col">
                 <span className="text-[10px] text-text-muted uppercase leading-none">Humidity</span>
                 <span className="font-medium">{status === 'loaded' ? `${analysisData?.session?.humidity}%` : '--%'}</span>
              </div>
            </div>
             <div className="flex items-center gap-2">
              <Wind size={16} className="text-text-muted" />
              <div className="flex flex-col">
                 <span className="text-[10px] text-text-muted uppercase leading-none">Wind</span>
                 <span className="font-medium">{status === 'loaded' ? `${analysisData?.session?.wind} km/h` : '-- km/h'}</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Eye size={16} className="text-text-muted" />
              <div className="flex flex-col">
                 <span className="text-[10px] text-text-muted uppercase leading-none">Condition</span>
                 <span className="font-medium text-accent-blue">{status === 'loaded' ? (analysisData?.session?.condition || analysisData?.weather?.condition) : '---'}</span>
              </div>
            </div>
          </div>
        </footer>

      </main>

      <LapPredictionModal isOpen={activeModal === 'lapPrediction'} onClose={() => setActiveModal(null)} status={status} data={analysisData} />
      <RecommendationModal isOpen={activeModal === 'recommendations'} onClose={() => setActiveModal(null)} status={status} data={analysisData} />
      <SessionInfoModal 
        isOpen={isSessionModalOpen} 
        onClose={() => { setIsSessionModalOpen(false); setSelectedFile(null); }} 
        onSubmit={handleSessionSubmit} 
        file={selectedFile} 
      />
    </div>
  );
};

export default Dashboard;
