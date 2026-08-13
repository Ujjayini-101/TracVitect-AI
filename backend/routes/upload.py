from flask import Blueprint, request, jsonify
import os
import uuid
from werkzeug.utils import secure_filename
from routes.analysis import run_analysis_pipeline

upload_bp = Blueprint('upload', __name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@upload_bp.route('/api/upload', methods=['POST'])
def upload_video():
    """
    Receives a video file, triggers the AI analysis pipeline,
    and returns the structured JSON response.
    """
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided."}), 400
        
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected file."}), 400
        
    try:
        import json
        session_data = {}
        if 'sessionData' in request.form:
            try:
                session_data = json.loads(request.form['sessionData'])
            except json.JSONDecodeError:
                pass

        # Save temporary local copy
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        video_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        
        file.save(video_path)
        
        # Trigger the pipeline
        analysis_result = run_analysis_pipeline(video_path, session_data)
        
        # Optional: cleanup local video file after analysis
        try:
            os.remove(video_path)
        except:
            pass
            
        return jsonify(analysis_result), 200
        
    except Exception as e:
        return jsonify({"error": f"An error occurred during processing: {str(e)}"}), 500
