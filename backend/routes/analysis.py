import os
import cv2
import uuid
import cloudinary
import cloudinary.uploader
import logging
import time
import numpy as np
import imageio
from ai.extract_frames import extract_frames
from ai.detect_weather import detect_weather
from ai.detect_road_damage import detect_road_damage
from ai.risk_score import calculate_risk, generate_future_lap_prediction
from ai.recommendations import generate_recommendations
from routes.report import generate_report

logger = logging.getLogger(__name__)


def make_json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, dict):
        return {
            key: make_json_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    return value


INTERNAL_ANALYSIS_KEYS = {
    "weather_frame_index",
    "wet_tracks",
    "dry_evidence_frames",
}


def configure_cloudinary():
    """Configure Cloudinary using environment variables. Validates credentials."""
    cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
    api_key = os.environ.get("CLOUDINARY_API_KEY")
    api_secret = os.environ.get("CLOUDINARY_API_SECRET")

    if not all([cloud_name, api_key, api_secret]):
        logger.error("Missing Cloudinary credentials in environment variables.")
        raise ValueError(
            "Missing required Cloudinary credentials. Please set CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET in your .env file."
        )

    cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret)


def upload_to_cloudinary(file_path, resource_type="video", format=None):
    """Uploads a file to Cloudinary and returns the secure URL.
    Adds video codec transformation for H.264 compatibility if resource_type is video.
    """
    try:
        configure_cloudinary()
        logger.info(f"Uploading {file_path} to Cloudinary...")

        upload_kwargs = {"resource_type": resource_type}
        if format:
            upload_kwargs["format"] = format

        if resource_type == "video":
            # Ensure H.264 mp4 delivery for browser compatibility
            upload_kwargs["format"] = "mp4"
            upload_kwargs["video_codec"] = "auto"
            upload_kwargs["transformation"] = [
                {"fetch_format": "mp4", "video_codec": "h264"}
            ]

        t0 = time.time()
        response = cloudinary.uploader.upload(file_path, **upload_kwargs)
        upload_time = time.time() - t0
        logger.info(
            f"Cloudinary upload completed in {upload_time:.2f}s. URL: {response.get('secure_url')}"
        )
        return response.get("secure_url"), upload_time
    except Exception as e:
        logger.error(f"Cloudinary upload error: {e}")
        return "", 0.0


def draw_overlays(frame, weather_data, road_damage_data, current_frame_idx=None):
    """
    Draw final TracVitect spatial overlays.

    Priority:
        Pothole RED
        Crack ORANGE
        Wet/Damp BLUE
        Drying YELLOW
        Safe GREEN

    Weather conditions are rendered using the spatial_grid returned
    by detect_weather(). Road-damage YOLO boxes are rendered last
    so they always remain visually dominant.
    """

    overlay_frame = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = frame.shape[:2]

    # ============================================================
    # TRACVITECT COLOR PALETTE (BGR - OpenCV format)
    # ============================================================

    GREEN = (0, 255, 0)  # Safe
    YELLOW = (0, 255, 255)  # Drying
    BLUE = (255, 0, 0)  # Wet / Damp
    ORANGE = (0, 165, 255)  # Crack
    RED = (0, 0, 255)  # Pothole

    # Weather fill should be subtle so the original road remains
    # clearly visible.
    WEATHER_ALPHA = 0.20

    # ============================================================
    # 1. SPATIAL WEATHER / TRACK CONDITION OVERLAY
    # ============================================================

    spatial_regions = weather_data.get("spatial_regions", [])

    for region in spatial_regions:

        WEATHER_MAX_STALE_FRAMES = int(os.environ.get("WEATHER_MAX_STALE_FRAMES", "8"))
        region_frame_idx = region.get("source_frame_index")
        if current_frame_idx is not None and region_frame_idx is not None:
            age = current_frame_idx - region_frame_idx
            if age > WEATHER_MAX_STALE_FRAMES:
                logger.info(
                    f"WET_RENDER: frame={current_frame_idx} region_frame={region_frame_idx} age={age} "
                    f"status=SKIPPED_STALE_REGION"
                )
                continue

        logger.info(
            f"WET_RENDER: frame={current_frame_idx} region_frame={region_frame_idx} "
            f"status=RENDERED condition={region.get('condition')}"
        )

        bbox = region.get("bbox")

        if not bbox or len(bbox) != 4:
            continue

        x, y, w, h = map(int, bbox)

        # --------------------------------------------------------
        # Clamp coordinates to actual frame
        # --------------------------------------------------------

        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(0, min(width, x + w))
        y2 = max(0, min(height, y + h))

        if x2 <= x1 or y2 <= y1:
            continue

        condition = str(region.get("condition", "Dry")).strip().lower()

        # ========================================================
        # WET / DAMP → BLUE RECTANGLE / CONTOUR
        # ========================================================

        if condition in ("wet", "damp"):

            color = BLUE

            # Fix the renderer to draw the actual wet mask
            wet_mask = region.get("mask")

            if wet_mask is not None:
                wet_mask_bool = wet_mask > 0
                color_layer = np.zeros_like(overlay_frame)
                color_layer[:] = BLUE

                # Actual wet-area fill
                overlay_frame[wet_mask_bool] = cv2.addWeighted(
                    overlay_frame[wet_mask_bool],
                    0.65,
                    color_layer[wet_mask_bool],
                    0.35,
                    0,
                )

                # Actual wet contours
                contours, _ = cv2.findContours(
                    wet_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(overlay_frame, contours, -1, BLUE, 3)

            # Wet/Damp confidence label.
            avg_conf = float(region.get("avg_confidence", 0.0))

            temporal_hits = int(region.get("temporal_hits", 0))

            text = f"{condition.upper()} {int(avg_conf * 100)}%"

            (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.60, 2)

            label_y1 = max(0, y1 - text_h - baseline - 6)

            label_y2 = max(text_h + baseline + 4, y1)

            label_x1 = x1
            label_x2 = min(width, x1 + text_w + 10)

            cv2.rectangle(
                overlay_frame, (label_x1, label_y1), (label_x2, label_y2), color, -1
            )

            cv2.putText(
                overlay_frame,
                text,
                (x1 + 5, max(text_h + 2, y1 - 6)),
                font,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            logger.info(
                f"WET_RENDER: frame={current_frame_idx} "
                f"condition={condition.upper()} "
                f"bbox={[x1, y1, x2-x1, y2-y1]} "
                f"confidence={avg_conf:.2f} "
                f"temporal_hits={temporal_hits} "
                f"status=RENDERED_MASK"
            )

        # ========================================================
        # DRYING → YELLOW RECTANGLE / CONTOUR
        # ========================================================

        elif condition == "drying":

            color = YELLOW
            contour = region.get("contour")

            if contour is not None:
                color_layer = overlay_frame.copy()
                cv2.drawContours(color_layer, [contour], -1, color, -1)
                cv2.addWeighted(
                    color_layer,
                    WEATHER_ALPHA,
                    overlay_frame,
                    1.0 - WEATHER_ALPHA,
                    0,
                    overlay_frame,
                )

                cv2.drawContours(overlay_frame, [contour], -1, color, 2)
            else:
                roi = overlay_frame[y1:y2, x1:x2]
                if roi.size > 0:
                    color_layer = np.full_like(roi, color)
                    cv2.addWeighted(
                        color_layer, WEATHER_ALPHA, roi, 1.0 - WEATHER_ALPHA, 0, roi
                    )
                cv2.rectangle(overlay_frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)

            cv2.putText(
                overlay_frame,
                "DRYING",
                (x1 + 6, max(y1 + 20, 20)),
                font,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        # ========================================================
        # DRY / SAFE → GREEN CIRCLE
        # ========================================================

        elif condition == "dry":

            centroid = region.get("centroid")
            if centroid is not None:
                center_x, center_y = centroid
            else:
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

            # Calculate actual bbox size
            w_region = x2 - x1
            h_region = y2 - y1

            # Scale radius according to actual region size
            # Substantially larger but still localized
            green_scale = float(os.environ.get("GREEN_SAFE_SCALE", "0.22"))
            green_min = int(os.environ.get("GREEN_SAFE_MIN_RADIUS", "60"))
            green_max = int(os.environ.get("GREEN_SAFE_MAX_RADIUS", "100"))

            base_radius = int(min(w_region, h_region) * green_scale)
            radius = max(green_min, min(green_max, base_radius))

            # Translucent green fill
            circle_layer = overlay_frame.copy()
            cv2.circle(
                circle_layer, (center_x, center_y), radius, GREEN, -1, cv2.LINE_AA
            )
            cv2.addWeighted(
                circle_layer, 0.20, overlay_frame, 0.80, 0, overlay_frame  # Subtle fill
            )

            # Green safe border
            cv2.circle(
                overlay_frame, (center_x, center_y), radius, GREEN, 3, cv2.LINE_AA
            )

            # Clearly readable SAFE label
            cv2.putText(
                overlay_frame,
                "SAFE Track",
                (max(0, center_x - 45), max(20, center_y - radius - 10)),
                font,
                0.60,
                GREEN,
                2,
                cv2.LINE_AA,
            )

    # ============================================================
    # 2. ROAD DAMAGE OVERLAY
    #    DRAW THIS AFTER WEATHER
    #    DAMAGE ALWAYS HAS VISUAL PRIORITY
    # ============================================================

    has_damage = len(road_damage_data) > 0

    for damage in road_damage_data:

        bbox = damage.get("bbox")

        if not bbox or len(bbox) != 4:
            continue

        x, y, w, h = map(int, bbox)

        # --------------------------------------------------------
        # Clamp YOLO coordinates
        # --------------------------------------------------------

        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(0, min(width, x + w))
        y2 = max(0, min(height, y + h))

        if x2 <= x1 or y2 <= y1:
            continue

        label = str(damage.get("type", "Damage"))
        conf = float(damage.get("confidence", 0))

        # ========================================================
        # POTHOLE → RED
        # ========================================================

        if label.lower() == "pothole":
            color = RED
            display_label = "POTHOLE"

        # ========================================================
        # CRACK → ORANGE
        # ========================================================

        elif label.lower() == "crack":
            color = ORANGE
            display_label = "CRACK"

        else:
            continue

        # --------------------------------------------------------
        # Localized translucent damage fill
        # --------------------------------------------------------

        roi = overlay_frame[y1:y2, x1:x2]

        if roi.size > 0:

            tint_box = np.full_like(roi, color, dtype=np.uint8)

            cv2.addWeighted(tint_box, 0.40, roi, 0.60, 0, roi)

        # --------------------------------------------------------
        # Strong damage border
        # --------------------------------------------------------

        cv2.rectangle(overlay_frame, (x1, y1), (x2 - 1, y2 - 1), color, 3)

        # --------------------------------------------------------
        # Label background
        # --------------------------------------------------------

        text = f"{display_label} {int(conf)}%"

        (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.60, 2)

        label_y1 = max(0, y1 - text_h - baseline - 6)
        label_y2 = max(text_h + baseline + 4, y1)

        label_x1 = x1
        label_x2 = min(width, x1 + text_w + 10)

        cv2.rectangle(
            overlay_frame, (label_x1, label_y1), (label_x2, label_y2), color, -1
        )

        # --------------------------------------------------------
        # Label text
        # --------------------------------------------------------

        cv2.putText(
            overlay_frame,
            text,
            (x1 + 5, max(text_h + 2, y1 - 6)),
            font,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # ============================================================
    # 3. OVERALL STATUS INDICATOR
    # ============================================================

    overall_condition = str(weather_data.get("condition", "Unknown")).strip().upper()

    # Damage takes priority
    if has_damage:

        status_text = "ROAD DAMAGE DETECTED"
        status_color = RED

    elif overall_condition == "WET":

        status_text = "TRACK CONDITION: WET"
        status_color = BLUE

    elif overall_condition == "DAMP":

        status_text = "TRACK CONDITION: DAMP"
        status_color = BLUE

    elif overall_condition == "DRYING":

        status_text = "TRACK CONDITION: DRYING"
        status_color = YELLOW

    elif overall_condition == "DRY":
        # Only shown when spatial_regions contains positive dry evidence
        # (i.e., confirmed wet regions exist and the complement is Dry)
        status_text = "TRACK CLEAR"
        status_color = GREEN

    elif overall_condition == "UNKNOWN":
        # No confirmed wet or dry evidence — do NOT say "TRACK CLEAR"
        status_text = "SCANNING..."
        status_color = YELLOW

    else:

        status_text = "SURFACE CAUTION"
        status_color = YELLOW

    # Status circle
    cv2.circle(overlay_frame, (18, 30), 8, status_color, -1)

    # Status text
    cv2.putText(
        overlay_frame, status_text, (35, 38), font, 0.80, status_color, 2, cv2.LINE_AA
    )

    # ============================================================
    # 4. F1 TRACK ROI DEBUG OVERLAY
    # ============================================================
    if os.environ.get("DEBUG_F1_ROI", "false").lower() == "true":
        from ai.track_roi import get_track_mask

        track_mask = get_track_mask(height, width)
        contours, _ = cv2.findContours(
            track_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay_frame, contours, -1, (255, 0, 255), 2)
        cv2.putText(
            overlay_frame,
            "F1 TRACK ROI",
            (width // 2 - 80, max(30, int(height * 0.05))),
            font,
            0.8,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return overlay_frame


def run_analysis_pipeline(video_path, session_data=None):
    """
    Orchestrates the complete AI workflow.
    """
    if session_data is None:
        session_data = {}
    t_start = time.time()
    logger.info(f"Starting analysis pipeline for video: {video_path}")

    timeline = []

    # Active hazard episodes for deduplication
    active_hazards = {}
    completed_hazards = []

    # ============================================================
    # PARTS 18-20: Risk aggregation — video-wide averages + peaks
    # currentRiskScore = average overall risk across entire video
    # riskBreakdown    = average component risks across entire video
    # peakRiskScore    = historical maximum frame risk (analytics only)
    # ============================================================
    total_risk_sum = 0.0
    risk_sample_count = 0
    risk_component_sums = {
        "wetness": 0.0,
        "cracks": 0.0,
        "roadDamage": 0.0,
        "visibility": 0.0,
    }
    peak_risk_score = 0.0
    peak_risk_breakdown = {
        "wetness": 0.0,
        "cracks": 0.0,
        "roadDamage": 0.0,
        "visibility": 0.0,
    }
    # Kept for generate_recommendations() which expects component maximums
    max_risk_components = {"wetness": 0, "cracks": 0, "roadDamage": 0, "visibility": 0}

    ROAD_DAMAGE_INFERENCE_INTERVAL = int(
        os.environ.get("ROAD_DAMAGE_INFERENCE_INTERVAL", "5")
    )
    ROAD_DAMAGE_MAX_STALE_FRAMES = int(
        os.environ.get("ROAD_DAMAGE_MAX_STALE_FRAMES", "5")
    )

    # Setup VideoWriter
    cap = cv2.VideoCapture(video_path)
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps == 0:
        source_fps = 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_duration = source_frame_count / source_fps if source_fps > 0 else 0
    cap.release()

    processed_video_path = f"processed/processed_{uuid.uuid4().hex}.mp4"
    os.makedirs("processed", exist_ok=True)

    # Using imageio for H.264 MP4 creation
    out = imageio.get_writer(
        processed_video_path,
        format="FFMPEG",
        mode="I",
        fps=source_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )

    # Cached AI results for Hybrid Frame Analysis
    last_weather_data = {"condition": "Unknown", "visibility": 100, "visual_wetness": 0}
    last_road_damage_data = []
    stale_frames_count = 0

    last_risk_score = 0
    last_risk_breakdown = {
        "wetness": 0,
        "cracks": 0,
        "roadDamage": 0,
        "visibility": 100,
    }

    logger.info("Beginning frame extraction and hybrid analysis...")

    metrics = {
        "source_frames_read": 0,
        "ai_frames_analyzed": 0,
        "frames_reused": 0,
        "output_frames_written": 0,
        "ai_inference_time": 0.0,
        "video_write_time": 0.0,
    }

    try:
        for frame, metadata in extract_frames(video_path):
            metrics["source_frames_read"] += 1
            frame_idx = metadata["frame_index"]
            timestamp = (
                frame_idx / source_fps
            )  # Ensure timestamp relies on original FPS
            should_run_ai = metadata["should_run_ai"]

            # ============================================================
            # WEATHER / WETNESS
            # IMPORTANT:
            # Run wet-surface detection on EVERY video frame.
            # Do NOT gate weather detection behind hybrid AI sampling.
            # ============================================================

            weather_data = detect_weather(frame, session_data, frame_idx=frame_idx)

            # ============================================================
            # ROAD DAMAGE
            # Keep hybrid/interval optimization for the heavier
            # road-damage detector.
            # ============================================================

            if should_run_ai:

                t_ai_start = time.time()

                # --- ROAD DAMAGE INFERENCE ---
                if (
                    metrics["ai_frames_analyzed"] % ROAD_DAMAGE_INFERENCE_INTERVAL
                ) == 0:

                    road_damage_data = detect_road_damage(frame, frame_idx=frame_idx)

                    # existing road-damage logging here...

                    stale_frames_count = 0

                else:
                    stale_frames_count += 1

                    if stale_frames_count <= ROAD_DAMAGE_MAX_STALE_FRAMES:
                        road_damage_data = last_road_damage_data
                    else:
                        road_damage_data = []

                # Weather was already calculated above.
                risk_score, risk_breakdown = calculate_risk(
                    weather_data, road_damage_data
                )

                metrics["ai_inference_time"] += time.time() - t_ai_start
                metrics["ai_frames_analyzed"] += 1

                # Cache latest results
                last_weather_data = weather_data
                last_road_damage_data = road_damage_data
                last_risk_score = risk_score
                last_risk_breakdown = risk_breakdown

            else:

                # No road-damage inference on this frame.
                # Keep previous road-damage result.
                road_damage_data = last_road_damage_data

                # Weather is NEVER reused here because it was
                # already freshly analyzed above.
                risk_score, risk_breakdown = calculate_risk(
                    weather_data, road_damage_data
                )

                # This frame reused the previous road-damage result.
                # Do not count it as a fresh AI inference.
                metrics["frames_reused"] += 1

                # Update cache
                last_weather_data = weather_data
                last_road_damage_data = road_damage_data
                last_risk_score = risk_score
                last_risk_breakdown = risk_breakdown

            # PARTS 18-20: Accumulate for video-wide averages AND maintain peaks
            total_risk_sum += risk_score
            risk_sample_count += 1

            risk_component_sums["wetness"] += risk_breakdown.get("wetness", 0.0)
            risk_component_sums["cracks"] += risk_breakdown.get("cracks", 0.0)
            risk_component_sums["roadDamage"] += 0.0  # Always 0 — PART 16
            risk_component_sums["visibility"] += risk_breakdown.get("visibility", 0.0)

            # Peak trackers — kept for analytics/reporting only
            if risk_score > peak_risk_score:
                peak_risk_score = risk_score
                peak_risk_breakdown = {
                    "wetness": risk_breakdown.get("wetness", 0.0),
                    "cracks": risk_breakdown.get("cracks", 0.0),
                    "roadDamage": 0.0,
                    "visibility": risk_breakdown.get("visibility", 0.0),
                }

            # max_risk_components kept for generate_recommendations() input
            for key in max_risk_components:
                max_risk_components[key] = max(
                    max_risk_components[key], risk_breakdown.get(key, 0)
                )

            # --- Hazard Deduplication Logic ---
            current_hazards = []

            # Map road_damage_data to hazards
            has_crack = any(d["type"] == "Crack" for d in road_damage_data)
            has_pothole = any(d["type"] == "Pothole" for d in road_damage_data)

            if has_crack:
                current_hazards.append(("Crack", "Medium", risk_score))
            if has_pothole:
                current_hazards.append(("Pothole", "High", risk_score))

            if weather_data.get("condition") == "Wet":
                current_hazards.append(("Wet Track", "Medium", risk_score))
            elif weather_data.get("condition") == "Damp":
                current_hazards.append(("Damp Track", "Medium", risk_score))
            elif weather_data.get("condition") == "Drying":
                current_hazards.append(("Drying Track", "Low", risk_score))

            if risk_score > 70:
                current_hazards.append(("High Risk", "Critical", risk_score))

            # Track ongoing hazards
            current_hazard_types = [h[0] for h in current_hazards]
            for h_type, severity, h_risk in current_hazards:
                if h_type not in active_hazards:
                    active_hazards[h_type] = {
                        "type": h_type,
                        "severity": severity,
                        "startTimestamp": timestamp,
                        "endTimestamp": timestamp,
                        "maxRisk": h_risk,
                    }
                else:
                    active_hazards[h_type]["endTimestamp"] = timestamp
                    active_hazards[h_type]["maxRisk"] = max(
                        active_hazards[h_type]["maxRisk"], h_risk
                    )

            # Close hazards that disappeared
            to_remove = []
            for h_type in active_hazards:
                if h_type not in current_hazard_types:
                    # Emit only if it lasted a little bit or to prevent spam
                    ep = active_hazards[h_type]
                    completed_hazards.append(
                        {
                            "timestamp": ep[
                                "startTimestamp"
                            ],  # Keep original key for UI compatibility, but represent start
                            "endTimestamp": ep["endTimestamp"],
                            "type": ep["type"],
                            "severity": ep["severity"],
                        }
                    )
                    to_remove.append(h_type)

            for h_type in to_remove:
                del active_hazards[h_type]

            # Timeline data
            timeline.append(
                {
                    "timestamp": timestamp,
                    "riskScore": risk_score,
                    "weather": weather_data["condition"],
                    "wetnessScore": risk_breakdown.get("wetness", 0),
                    "cracksScore": risk_breakdown.get("cracks", 0),
                    "roadDamageScore": risk_breakdown.get("roadDamage", 0),
                    "visibilityScore": risk_breakdown.get("visibility", 100),
                }
            )

            # Generate overlay and write frame
            t_write_start = time.time()
            overlay_frame = draw_overlays(
                frame, weather_data, road_damage_data, current_frame_idx=frame_idx
            )
            # imageio expects RGB
            out.append_data(cv2.cvtColor(overlay_frame, cv2.COLOR_BGR2RGB))
            metrics["video_write_time"] += time.time() - t_write_start
            metrics["output_frames_written"] += 1

        logger.info(f"Processed frames successfully: {metrics}")

    except Exception as e:
        logger.error(f"Error during pipeline execution: {e}", exc_info=True)
    finally:
        out.close()

    # Close any remaining active hazards
    for h_type, ep in active_hazards.items():
        completed_hazards.append(
            {
                "timestamp": ep["startTimestamp"],
                "endTimestamp": ep["endTimestamp"],
                "type": ep["type"],
                "severity": ep["severity"],
            }
        )

    # ============================================================
    # PARTS 18-21: Compute video-wide averages and build response values
    # ============================================================
    _n = max(1, risk_sample_count)

    average_risk_score = round(total_risk_sum / _n, 2)

    average_risk_breakdown = {
        "wetness": round(risk_component_sums["wetness"] / _n, 2),
        "cracks": round(risk_component_sums["cracks"] / _n, 2),
        "roadDamage": 0.0,
        "visibility": round(risk_component_sums["visibility"] / _n, 2),
    }

    peak_risk_score = round(peak_risk_score, 2)

    # PART 29: Final summary logging
    logger.info(
        f"RISK_SUMMARY: currentAverage={average_risk_score} "
        f"average={average_risk_score} peak={peak_risk_score} "
        f"samples={risk_sample_count}"
    )
    logger.info(
        f"BREAKDOWN_SUMMARY: "
        f"wetnessAverage={average_risk_breakdown['wetness']} "
        f"cracksAverage={average_risk_breakdown['cracks']} "
        f"visibilityAverage={average_risk_breakdown['visibility']} "
        f"roadDamage=0.00"
    )

    # --- Local MP4 Validation ---
    logger.info("Validating output video...")
    try:
        if (
            not os.path.exists(processed_video_path)
            or os.path.getsize(processed_video_path) == 0
        ):
            raise ValueError("Processed video file is missing or empty.")

        val_cap = cv2.VideoCapture(processed_video_path)
        if not val_cap.isOpened():
            raise ValueError("Failed to open processed video with OpenCV.")

        val_fps = val_cap.get(cv2.CAP_PROP_FPS)
        val_width = int(val_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        val_height = int(val_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        val_frame_count = int(val_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        val_duration = val_frame_count / val_fps if val_fps > 0 else 0

        if val_frame_count <= 0 or val_width <= 0 or val_height <= 0:
            raise ValueError(
                f"Processed video has invalid dimensions/frames. Frames: {val_frame_count}, {val_width}x{val_height}"
            )

        # Sample frames to ensure not black
        sampled_frames = 0
        non_black_frames = 0
        step = max(1, val_frame_count // 5)
        for i in range(0, val_frame_count, step):
            val_cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, val_frame = val_cap.read()
            if ret:
                sampled_frames += 1
                if np.sum(val_frame) > 0:
                    non_black_frames += 1

        val_cap.release()

        if sampled_frames > 0 and non_black_frames == 0:
            raise ValueError(
                "All sampled frames in the processed video were completely black."
            )

        logger.info(
            f"Validation Passed! Output frames: {val_frame_count}, Output FPS: {val_fps}, Output Duration: {val_duration:.2f}s"
        )

    except Exception as e:
        logger.error(f"Video validation failed: {e}")
        raise ValueError(f"Video validation failed: {e}")

    future_lap_prediction = generate_future_lap_prediction(timeline)
    recommendations = generate_recommendations(average_risk_score, max_risk_components)

    # Upload processed video
    processed_video_url, cloudinary_upload_time = upload_to_cloudinary(
        processed_video_path, resource_type="video"
    )

    # PART 21: Response — currentRiskScore and riskBreakdown are video-wide averages.
    # peakRiskScore is separate historical information only.
    # ============================================================
    # JSON-SAFE WEATHER RESPONSE
    # ============================================================
    #
    # IMPORTANT:
    # last_weather_data contains spatial_regions with OpenCV/NumPy
    # arrays such as masks and contours.
    #
    # Those arrays are required internally for video rendering,
    # but MUST NOT be sent through Flask jsonify().
    # ============================================================

    safe_weather = {
        "condition": str(last_weather_data.get("condition", "Unknown")),
        "visibility": float(last_weather_data.get("visibility", 100)),
        "visual_wetness": float(last_weather_data.get("visual_wetness", 0)),
        "wetness_risk": float(last_weather_data.get("wetness_risk", 0)),
    }

    # Preserve useful spatial information while removing NumPy arrays.
    safe_spatial_regions = []

    for region in last_weather_data.get("spatial_regions", []):

        safe_region = {
            "condition": str(region.get("condition", "Unknown")),
            "bbox": [int(v) for v in region.get("bbox", [0, 0, 0, 0])],
            "avg_confidence": float(region.get("avg_confidence", 0.0)),
            "temporal_hits": int(region.get("temporal_hits", 0)),
            "source_frame_index": (
                int(region["source_frame_index"])
                if region.get("source_frame_index") is not None
                else None
            ),
        }

        # Centroid may be a NumPy value.
        centroid = region.get("centroid")

        if centroid is not None:
            safe_region["centroid"] = [
                int(centroid[0]),
                int(centroid[1]),
            ]

        # DO NOT include:
        #
        # region["mask"]
        # region["contour"]
        #
        # They are NumPy/OpenCV arrays and are only required
        # internally for drawing the processed video.

        safe_spatial_regions.append(safe_region)

    safe_weather["spatial_regions"] = safe_spatial_regions

    # ============================================================
    # CLEAN PUBLIC SESSION OBJECT
    # ============================================================
    # Copy user session fields and strip internal temporal tracking
    # state inserted by detect_weather().
    # ============================================================

    safe_session = {}
    for key, val in session_data.items():
        if key not in INTERNAL_ANALYSIS_KEYS:
            safe_session[key] = val

    # ============================================================
    # FINAL JSON-SERIALIZABLE RESPONSE
    # ============================================================

    response = {
        "currentRiskScore": float(average_risk_score),
        "averageRiskScore": float(average_risk_score),
        "peakRiskScore": float(peak_risk_score),
        "peakRiskBreakdown": {
            key: float(value) for key, value in peak_risk_breakdown.items()
        },
        "riskBreakdown": {
            key: float(value) for key, value in average_risk_breakdown.items()
        },
        "timeline": timeline,
        "events": completed_hazards,
        "futureLapPrediction": future_lap_prediction,
        "recommendations": recommendations,
        "weather": safe_weather,
        "session": safe_session,
        "processedVideo": processed_video_url,
        "report": "",
    }

    # ============================================================
    # DEFENSIVE JSON SANITIZATION (BEFORE PDF GENERATION)
    # ============================================================
    # Ensure the response object contains only JSON-serializable
    # primitives before passing it to generate_report() and before
    # returning it to Flask jsonify().
    # ============================================================

    response = make_json_safe(response)

    # Generate report and upload if possible
    t_pdf_start = time.time()
    report_path = generate_report(response)
    pdf_generation_time = time.time() - t_pdf_start

    if report_path and os.path.exists(report_path) and os.path.getsize(report_path) > 0:
        # Validate PDF header
        try:
            with open(report_path, "rb") as f:
                header = f.read(5)
                if header != b"%PDF-":
                    logger.error("Generated PDF does not have a valid %PDF- header.")
                    report_path = None
        except Exception as e:
            logger.error(f"Error validating PDF: {e}")
            report_path = None

    if report_path:
        response["report"] = f"/processed/{os.path.basename(report_path)}"

    total_processing_time = time.time() - t_start

    logger.info(f"--- Timing Report ---")
    logger.info(f"Total processing time: {total_processing_time:.2f}s")
    logger.info(f"AI inference time: {metrics['ai_inference_time']:.2f}s")
    logger.info(f"Video writing time: {metrics['video_write_time']:.2f}s")
    logger.info(f"Cloudinary upload time: {cloudinary_upload_time:.2f}s")
    logger.info(f"PDF generation time: {pdf_generation_time:.2f}s")

    # Final defensive sanitization pass after report path is set
    response = make_json_safe(response)

    return response
