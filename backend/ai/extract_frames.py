import cv2
import numpy as np

# Configurable constants for Hybrid Frame Analysis
MOTION_THRESHOLD = 30  # Pixel difference threshold
MAX_INTERVAL_FRAMES = 30  # Force AI analysis every 30 frames even if no motion

def extract_frames(video_path):
    """
    Generator that reads a video and yields frames along with metadata.
    Implements Hybrid Frame Analysis to flag if a frame needs full AI processing.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise Exception(f"Failed to open video file: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30.0  # Fallback
        
    frame_idx = 0
    prev_frame_gray = None
    frames_since_last_ai = MAX_INTERVAL_FRAMES  # Force first frame to be analyzed
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            timestamp = frame_idx / fps
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)
            
            should_run_ai = False
            
            if prev_frame_gray is None or frames_since_last_ai >= MAX_INTERVAL_FRAMES:
                should_run_ai = True
            else:
                # Compute absolute difference
                frame_diff = cv2.absdiff(prev_frame_gray, gray_frame)
                _, thresh = cv2.threshold(frame_diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
                
                # Calculate percentage of changed pixels
                changed_pixels = cv2.countNonZero(thresh)
                total_pixels = thresh.shape[0] * thresh.shape[1]
                change_percentage = (changed_pixels / total_pixels) * 100
                
                # If more than 2% of pixels changed significantly
                if change_percentage > 2.0:
                    should_run_ai = True
            
            if should_run_ai:
                prev_frame_gray = gray_frame.copy()
                frames_since_last_ai = 0
            else:
                frames_since_last_ai += 1
                
            metadata = {
                "frame_index": frame_idx,
                "timestamp": timestamp,
                "should_run_ai": should_run_ai
            }
            
            yield frame, metadata
            frame_idx += 1
            
    finally:
        cap.release()
