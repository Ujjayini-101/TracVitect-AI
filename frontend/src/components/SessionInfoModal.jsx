import React, { useState } from 'react';
import { X, Calendar, MapPin, Flag, ThermometerSun, Droplets, Wind, CloudSun } from 'lucide-react';
import toast from 'react-hot-toast';

const SessionInfoModal = ({ isOpen, onClose, onSubmit, file }) => {
  const [formData, setFormData] = useState({
    track: '',
    sessionName: '',
    date: new Date().toISOString().split('T')[0],
    airTemp: '',
    trackTemp: '',
    humidity: '',
    wind: '',
    weather: ''
  });

  if (!isOpen) return null;

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({ ...prev, [name]: value }));
  };

  const handleSubmit = (e) => {
    e.preventDefault();

    // Validation
    if (!formData.track || !formData.sessionName || !formData.date || !formData.weather) {
      toast.error('Please fill out all text and dropdown fields.');
      return;
    }

    const airT = parseFloat(formData.airTemp);
    const trackT = parseFloat(formData.trackTemp);
    const hum = parseFloat(formData.humidity);
    const wnd = parseFloat(formData.wind);

    if (isNaN(airT) || isNaN(trackT) || isNaN(hum) || isNaN(wnd)) {
      toast.error('Temperatures, humidity, and wind must be valid numbers.');
      return;
    }

    if (hum < 0 || hum > 100) {
      toast.error('Humidity must be between 0 and 100%.');
      return;
    }

    if (wnd < 0) {
      toast.error('Wind speed cannot be negative.');
      return;
    }

    onSubmit({
      track: formData.track,
      sessionName: formData.sessionName,
      date: formData.date,
      airTemp: airT,
      trackTemp: trackT,
      humidity: hum,
      wind: wnd,
      condition: formData.weather // Use condition instead of weather to match schema if needed
    });
  };

  return (
    <div className="fixed inset-0 bg-black/80 backdrop-blur-sm z-[100] flex items-center justify-center p-4">
      <div className="bg-dark-bg border border-dark-border rounded-xl w-full max-w-2xl overflow-hidden flex flex-col shadow-2xl">
        
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-dark-border bg-dark-card/50">
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
              <span className="w-2 h-6 bg-accent-red rounded-full block"></span>
              Session Information
            </h2>
            <p className="text-sm text-text-muted mt-1 ml-4">Mandatory details required before AI analysis</p>
          </div>
          <button 
            onClick={onClose}
            className="p-2 text-text-muted hover:text-white hover:bg-dark-border rounded-lg transition-colors"
          >
            <X size={20} />
          </button>
        </div>

        {/* Form Content */}
        <form onSubmit={handleSubmit} className="p-6 flex flex-col gap-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            
            <div className="space-y-4">
              <h3 className="text-sm font-semibold text-text-main flex items-center gap-2 mb-4">
                <MapPin size={16} className="text-accent-red" /> General Info
              </h3>
              
              <div>
                <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Track / Circuit</label>
                <input 
                  type="text" 
                  name="track"
                  value={formData.track}
                  onChange={handleChange}
                  className="w-full bg-dark-card border border-dark-border rounded-lg px-4 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                  placeholder="e.g., Bahrain International Circuit"
                  required
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Session</label>
                <div className="relative">
                  <Flag size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                  <input 
                    type="text" 
                    name="sessionName"
                    value={formData.sessionName}
                    onChange={handleChange}
                    className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-4 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                    placeholder="e.g., Formation Lap, FP1, Q1"
                    required
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Date</label>
                <div className="relative">
                  <Calendar size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                  <input 
                    type="date" 
                    name="date"
                    value={formData.date}
                    onChange={handleChange}
                    className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-4 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors [color-scheme:dark]"
                    required
                  />
                </div>
              </div>
            </div>

            <div className="space-y-4">
              <h3 className="text-sm font-semibold text-text-main flex items-center gap-2 mb-4">
                <CloudSun size={16} className="text-accent-red" /> Environmental Context
              </h3>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Air Temp (°C)</label>
                  <div className="relative">
                    <ThermometerSun size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                    <input 
                      type="number" 
                      step="0.1"
                      name="airTemp"
                      value={formData.airTemp}
                      onChange={handleChange}
                      className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-3 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                      placeholder="26.0"
                      required
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Track Temp (°C)</label>
                  <div className="relative">
                    <ThermometerSun size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                    <input 
                      type="number" 
                      step="0.1"
                      name="trackTemp"
                      value={formData.trackTemp}
                      onChange={handleChange}
                      className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-3 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                      placeholder="31.0"
                      required
                    />
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Humidity (%)</label>
                  <div className="relative">
                    <Droplets size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                    <input 
                      type="number"
                      step="1"
                      min="0"
                      max="100"
                      name="humidity"
                      value={formData.humidity}
                      onChange={handleChange}
                      className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-3 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                      placeholder="78"
                      required
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Wind (km/h)</label>
                  <div className="relative">
                    <Wind size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
                    <input 
                      type="number" 
                      step="0.1"
                      min="0"
                      name="wind"
                      value={formData.wind}
                      onChange={handleChange}
                      className="w-full bg-dark-card border border-dark-border rounded-lg pl-10 pr-3 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors"
                      placeholder="12"
                      required
                    />
                  </div>
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-text-muted mb-1 uppercase tracking-wider">Weather Condition</label>
                <select 
                  name="weather"
                  value={formData.weather}
                  onChange={handleChange}
                  className="w-full bg-dark-card border border-dark-border rounded-lg px-4 py-2.5 text-white focus:outline-none focus:border-accent-red transition-colors appearance-none"
                  required
                >
                  <option value="" disabled>Select Condition...</option>
                  <option value="Clear">Clear</option>
                  <option value="Cloudy">Cloudy</option>
                  <option value="Drizzle">Drizzle</option>
                  <option value="Rain">Rain</option>
                </select>
              </div>

            </div>
          </div>
          
          <div className="mt-4 pt-6 border-t border-dark-border flex justify-end gap-4">
            <button 
              type="button" 
              onClick={onClose}
              className="px-6 py-2.5 text-sm font-medium text-text-muted hover:text-white transition-colors"
            >
              Cancel
            </button>
            <button 
              type="submit"
              className="px-8 py-2.5 text-sm font-semibold text-white bg-accent-red hover:bg-red-600 rounded-lg transition-colors shadow-[0_0_15px_rgba(224,40,40,0.3)]"
            >
              Start Analysis
            </button>
          </div>
        </form>

      </div>
    </div>
  );
};

export default SessionInfoModal;
