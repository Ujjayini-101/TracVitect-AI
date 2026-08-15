import os
import cv2
import json
import time
import requests
import subprocess
import logging
logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')

from routes.analysis import run_analysis_pipeline

from dotenv import load_dotenv
load_dotenv()
import ai.models as models
models.load_all_models()

def get_video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "filename": os.path.basename(path),
        "location": path,
        "size_bytes": os.path.getsize(path),
        "duration": duration,
        "resolution": f"{int(width)}x{int(height)}",
        "fps": fps,
        "frame_count": int(frame_count)
    }

def verify_cloudinary_url(url):
    try:
        resp = requests.get(url, stream=True)
        return {
            "status": resp.status_code,
            "content_type": resp.headers.get("Content-Type"),
            "content_length": resp.headers.get("Content-Length")
        }
    except Exception as e:
        return {"error": str(e)}

def main():
    print("--- Starting Verification ---")
    video_path = "uploads/wet_track.mp4"
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found")
        return
        
    info = get_video_info(video_path)
    print("Video Info:", json.dumps(info, indent=2))
    
    session_data = {
        "track": "Bahrain International Circuit",
        "sessionName": "Formation Lap",
        "date": "2026-08-09",
        "airTemp": 26,
        "trackTemp": 31,
        "humidity": 78,
        "wind": 12,
        "condition": "Cloudy"
    }
    
    print("Running Pipeline...")
    t0 = time.time()
    try:
        res = run_analysis_pipeline(video_path, session_data)
        print(f"Pipeline finished in {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"Pipeline Failed: {e}")
        return
        
    # Write response to file to avoid console overflow
    with open("verify_result.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved result to verify_result.json")
    
    print("Verifying Video URL:", res.get("processedVideo"))
    vid_meta = verify_cloudinary_url(res.get("processedVideo"))
    print("Video Meta:", vid_meta)
    
    print("Verifying PDF URL:", res.get("report"))
    pdf_meta = verify_cloudinary_url(res.get("report"))
    print("PDF Meta:", pdf_meta)

if __name__ == "__main__":
    main()
