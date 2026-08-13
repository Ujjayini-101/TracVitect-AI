// API services for TracVitect AI Final Integration

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000';

export const uploadVideo = async (file, sessionData) => {
  try {
    const formData = new FormData();
    formData.append('video', file);
    if (sessionData) {
      formData.append('sessionData', JSON.stringify(sessionData));
    }

    const response = await fetch(`${API_BASE_URL}/api/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => null);
      throw new Error(errorData?.error || 'Video upload and analysis failed');
    }

    const data = await response.json();
    return data;
  } catch (error) {
    console.error('API uploadVideo error:', error);
    throw error;
  }
};

export const downloadVideo = async (videoId) => {
  // handled in UI directly using the URL
  return { status: 'error', message: 'Use direct URL to download' };
};

export const getReport = async (videoId) => {
  // handled in UI directly using the URL
  return { status: 'error', message: 'Use direct URL to view report' };
};
