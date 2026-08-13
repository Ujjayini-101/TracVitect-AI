import React, { useState, useEffect, forwardRef, useImperativeHandle, useRef } from 'react';
import { UploadCloud, Play, Settings, Maximize, Volume2, Pause } from 'lucide-react';
import { uploadVideo } from '../services/api';

const VideoPlayer = forwardRef(({ onVideoSelected, videoUrl, isProcessing }, ref) => {
  const [dragActive, setDragActive] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const videoRef = useRef(null);

  const resolveVideoUrl = (url) => {
    if (!url) return '';
    if (url.startsWith('http://') || url.startsWith('https://')) {
      return url;
    }
    const path = url.startsWith('/') ? url.substring(1) : url;
    return `http://localhost:5000/${path}`;
  };

  useImperativeHandle(ref, () => ({
    seekTo: (time) => {
      if (videoRef.current) {
        videoRef.current.currentTime = time;
        if (!isPlaying) {
          videoRef.current.play().catch(e => console.log('Autoplay prevented', e));
          setIsPlaying(true);
        }
      }
    }
  }));

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      if (onVideoSelected) onVideoSelected(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      if (onVideoSelected) onVideoSelected(e.target.files[0]);
    }
  };

  const togglePlay = () => {
    if (videoRef.current) {
      if (isPlaying) {
        videoRef.current.pause();
      } else {
        videoRef.current.play();
      }
      setIsPlaying(!isPlaying);
    }
  };

  const handleTimeUpdate = () => {
    if (videoRef.current) {
      const p = (videoRef.current.currentTime / videoRef.current.duration) * 100;
      setProgress(p || 0);
    }
  };

  const [loadProgress, setLoadProgress] = useState(0);

  useEffect(() => {
    let interval;
    if (isProcessing) {
      setLoadProgress(0);
      interval = setInterval(() => {
        setLoadProgress((prev) => {
          if (prev >= 99) {
            clearInterval(interval);
            return 99;
          }
          const increment = prev > 80 ? 0.3 : prev > 50 ? 0.8 : 1.5;
          return Math.min(99, prev + increment);
        });
      }, 400);
    } else {
      setLoadProgress(0);
    }
    return () => clearInterval(interval);
  }, [isProcessing]);

  const getProcessingStage = (p) => {
    if (p < 15) return { stage: "Analysing the track video", desc: "AI vision pipeline is processing the uploaded footage" };
    if (p < 30) return { stage: "Video frames are getting extracted", desc: "Processing spatial and temporal data" };
    if (p < 55) return { stage: "Extraction completed - generating processed video", desc: "Applying visual overlays and hazard detection" };
    if (p < 75) return { stage: "Finalizing the processed video", desc: "Aggregating frame-level risk scores" };
    if (p < 90) return { stage: "Generating report PDF", desc: "Compiling analysis results and recommendations" };
    return { stage: "Rendering video to frontend", desc: "Preparing dashboard presentation" };
  };

  if (!isProcessing && !videoUrl) {
    return (
      <div 
        className={`w-full h-full min-h-90 bg-dark-card border-2 border-dashed rounded-xl flex flex-col items-center justify-center transition-colors ${dragActive ? 'border-accent-red bg-accent-red/5' : 'border-dark-border hover:border-gray-600'}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <UploadCloud size={48} className="text-text-muted mb-4" />
        <h3 className="text-lg font-medium text-text-main mb-1">Upload Track Video</h3>
        <p className="text-sm text-text-muted mb-6">MP4, MOV, AVI up to 2GB</p>
        <label className="px-6 py-2 bg-dark-border hover:bg-gray-700 text-text-main rounded-lg cursor-pointer transition-colors text-sm font-medium">
          Select Video
          <input type="file" className="hidden" accept="video/mp4,video/x-m4v,video/*" onChange={handleFileChange} />
        </label>
      </div>
    );
  }

  if (isProcessing) {
    const { stage, desc } = getProcessingStage(loadProgress);
    return (
      <div className="w-full h-full min-h-90 bg-dark-card border border-dark-border rounded-xl flex flex-col items-center justify-center relative overflow-hidden">
        <div className="absolute inset-0 bg-linear-to-b from-accent-red/5 to-transparent animate-pulse opacity-50"></div>
        <div className="relative z-10 flex flex-col items-center">
          <div className="relative w-20 h-20 mb-6 flex items-center justify-center">
            <div className="absolute inset-0 rounded-full border-4 border-dark-border"></div>
            <div className="absolute inset-0 rounded-full border-4 border-transparent border-t-accent-red border-r-accent-red animate-spin" style={{ animationDuration: '1.5s' }}></div>
            <div className="absolute inset-0 rounded-full border-4 border-transparent border-b-accent-red opacity-30 animate-spin" style={{ animationDuration: '2s', animationDirection: 'reverse' }}></div>
            <span className="text-[10px] font-bold text-accent-red">{Math.round(loadProgress)}%</span>
          </div>
          <div className="h-16 flex flex-col items-center justify-center">
            <h3 className="text-lg font-medium text-text-main text-center animate-in fade-in slide-in-from-bottom-2 duration-500" key={stage}>{stage}</h3>
            <p className="text-sm text-text-muted mt-2 text-center flex items-center gap-2 animate-in fade-in duration-700" key={desc}>
              <span className="w-1.5 h-1.5 rounded-full bg-accent-red animate-ping opacity-75"></span>
              {desc}
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="w-full h-full bg-dark-card rounded-xl overflow-hidden relative flex flex-col border border-dark-border group">
      <div className="flex-1 bg-black relative flex items-center justify-center overflow-hidden">
        {videoUrl ? (
          <video 
            ref={videoRef}
            className="w-full h-full object-cover"
            onTimeUpdate={handleTimeUpdate}
            onEnded={() => setIsPlaying(false)}
            crossOrigin="anonymous"
          >
            <source src={resolveVideoUrl(videoUrl)} type="video/mp4" />
          </video>
        ) : (
           <div className="text-text-muted">No video available</div>
        )}
      </div>
      
      {/* Custom Player Controls */}
      <div className="absolute bottom-0 left-0 right-0 p-4 z-30 bg-linear-to-t from-black to-transparent">
        <div className="flex items-center gap-3">
          <button onClick={togglePlay} className="text-white hover:text-accent-red transition-colors">
            {isPlaying ? <Pause size={20} /> : <Play size={20} />}
          </button>
          
          <div className="flex-1 h-1.5 bg-gray-600 rounded-full relative cursor-pointer group" onClick={(e) => {
            if (videoRef.current) {
               const rect = e.currentTarget.getBoundingClientRect();
               const pos = (e.clientX - rect.left) / rect.width;
               videoRef.current.currentTime = pos * videoRef.current.duration;
            }
          }}>
            <div className="absolute left-0 top-0 bottom-0 bg-accent-red rounded-full" style={{ width: `${progress}%` }}></div>
            <div className="absolute top-1/2 -translate-y-1/2 w-3 h-3 bg-white rounded-full shadow opacity-0 group-hover:opacity-100 transition-opacity" style={{ left: `${progress}%`, transform: 'translate(-50%, -50%)' }}></div>
          </div>
          
          <button className="text-white hover:text-gray-300 transition-colors">
            <Volume2 size={20} />
          </button>
          <button className="text-white hover:text-gray-300 transition-colors">
            <Settings size={20} />
          </button>
          <button className="text-white hover:text-gray-300 transition-colors" onClick={() => {
            if (videoRef.current) {
              if (videoRef.current.requestFullscreen) {
                videoRef.current.requestFullscreen();
              }
            }
          }}>
            <Maximize size={20} />
          </button>
        </div>
      </div>
    </div>
  );
});

VideoPlayer.displayName = 'VideoPlayer';

export default VideoPlayer;
