import logging
from flask import Flask
from flask_cors import CORS
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from ai.models import load_all_models
from routes.upload import upload_bp
import os
from flask import send_from_directory

app = Flask(__name__)
CORS(app)

# Load AI models on startup
logger.info("Starting TracVitect AI Backend...")
load_all_models()

# Register routes
app.register_blueprint(upload_bp)

@app.route('/processed/<path:filename>')
def serve_processed(filename):
    return send_from_directory(os.path.join(app.root_path, 'processed'), filename)

@app.route('/reports/<path:filename>')
def serve_reports(filename):
    return send_from_directory(os.path.join(app.root_path, 'reports'), filename)

if __name__ == "__main__":
    logger.info("Flask app running on port 5000")
    app.run(debug=True, port=5000)
