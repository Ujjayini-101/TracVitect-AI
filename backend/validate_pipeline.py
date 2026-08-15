import os
import sys
import logging
import json
from ai.models import load_all_models
from routes.analysis import run_analysis_pipeline
from ai.recommendations import call_groq_api
import urllib.request
import urllib.error
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)

def test_groq():
    load_dotenv()
    print("Testing Groq API directly...")
    messages = [{"role": "user", "content": "Say 'hello world' in JSON format: {\"message\": \"hello world\"}"}]
    try:
        response = call_groq_api(messages)
        print(f"Groq Success: {response}")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"Groq HTTP {e.code}: {body}")
    except Exception as e:
        print(f"Groq Exception: {e}")

def main():
    load_dotenv()
    test_groq()
    
    video_path = "uploads/wet_track.mp4"
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
        
    print("Initializing models...")
    load_all_models()
    
    print("Running pipeline...")
    session_data = {"condition": "Dry"}
    
    try:
        response = run_analysis_pipeline(video_path, session_data)
        
        print("\n--- Validation Success ---")
        print(f"Processed Video URL: {response.get('processedVideo')}")
        print(f"Timeline entries: {len(response.get('timeline', []))}")
        print(f"Risk Score: {response.get('currentRiskScore')}")
        print(f"Recommendations: {response.get('recommendations')}")
        
    except Exception as e:
        print(f"\n--- Validation Failed ---")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
