import os
import torch
import logging
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

# Global variables for models
road_damage_model = None
wet_surface_model = None  # YOLOv8s-Seg wetness detector


def load_all_models():
    global road_damage_model, wet_surface_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading AI Models... Detected device: {device}")

    # --- Road Damage Detection Model (Crack/Pothole) — UNCHANGED ---
    model_repo = os.environ.get(
        "ROAD_DAMAGE_MODEL", "vinothvikas1987/pothole-detection-yolov8"
    )
    logger.info(f"Loading Road Damage Detection Model ({model_repo})...")

    try:
        model_path = hf_hub_download(repo_id=model_repo, filename="best.pt")
        logger.info(f"Model cached at {model_path}")
        road_damage_model = YOLO(model_path)
        if device == "cuda":
            road_damage_model.to("cuda")
    except Exception as e:
        logger.error(
            f"Error loading road-damage model. Fallback to OpenCV tracking only. Error: {e}"
        )

    # --- Wet-Surface Segmentation Model (YOLOv8s-Seg) ---

    # F1-adapted wetness segmentation model

    _backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    _default_wet_path = os.path.join(
        _backend_dir, "models", "wet_surface_f1_adapted_v2.pt"
    )

    wet_model_path = os.environ.get("WET_SURFACE_MODEL_PATH", _default_wet_path)

    logger.info(f"Loading F1 Wet-Surface Segmentation Model from: {wet_model_path}")

    try:
        if not os.path.exists(wet_model_path):
            raise FileNotFoundError(
                f"Wet-surface model file not found: {wet_model_path}"
            )

        wet_surface_model = YOLO(wet_model_path)

        if device == "cuda":
            wet_surface_model.to("cuda")

        # --------------------------------------------------------
        # Safety checks: verify this is actually a segmentation
        # model with the expected single wet_surface class.
        # --------------------------------------------------------

        logger.info(
            f"Wet model loaded successfully. "
            f"task={wet_surface_model.task}, "
            f"classes={wet_surface_model.names}"
        )

        if wet_surface_model.task != "segment":
            raise ValueError(
                f"Expected segmentation model, got task={wet_surface_model.task}"
            )

        names = wet_surface_model.names

        if not isinstance(names, dict) or "wet_surface" not in names.values():
            raise ValueError(f"Unexpected wet model classes: {names}")

    except Exception as e:
        logger.error(
            f"Failed to load F1 wet-surface model from "
            f"'{wet_model_path}'. "
            f"Wetness detection will be disabled. Error: {e}",
            exc_info=True,
        )

        wet_surface_model = None

    logger.info("Models loaded/configured successfully.")
