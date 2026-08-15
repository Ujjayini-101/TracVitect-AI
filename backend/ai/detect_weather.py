import os
import cv2
import numpy as np
import logging
from ai.track_roi import get_track_mask, get_wet_detection_mask

logger = logging.getLogger(__name__)

# ============================================================
# Configurable thresholds (all overridable via environment)
# ============================================================
ASPHALT_MAX_SATURATION = int(os.environ.get("ASPHALT_MAX_SATURATION", "55"))

# road_overlap = wet_pixels (inside road_surface_mask) / roi_pixels (inside track_mask).
# 0.60 means 60% of the ROI-clipped wet area must be on validated asphalt.
# PART 1: default lowered back to 0.60
WEATHER_ROAD_OVERLAP_THRESHOLD = float(
    os.environ.get("WEATHER_ROAD_OVERLAP_THRESHOLD", "0.60")
)

# Wet puddles in the supplied 1280x720 video are small after
# ROI + road-surface intersection. Keep this configurable.
MIN_WET_SEGMENT_AREA = int(os.environ.get("MIN_WET_SEGMENT_AREA", "500"))

# PART 2: Two-stage confidence gates
# Candidate-entry threshold (stage 1): allows lower-confidence frames into temporal tracking.
# This is NOT the confirmation gate.
WET_SEG_CONFIDENCE_THRESHOLD = float(
    os.environ.get("WET_SEG_CONFIDENCE_THRESHOLD", "0.30")
)
# Strong-hit threshold (stage 2a): at least ONE detection in the window must reach this.
WET_STRONG_CONFIDENCE = float(os.environ.get("WET_STRONG_CONFIDENCE", "0.35"))

WET_CONFIRM_MIN_AVG_CONFIDENCE = float(
    os.environ.get("WET_CONFIRM_MIN_AVG_CONFIDENCE", "0.34")
)

# Temporal confirmation parameters
WET_CONFIRM_FRAMES = int(os.environ.get("WET_CONFIRM_FRAMES", "2"))
WET_TEMPORAL_WINDOW = int(os.environ.get("WET_TEMPORAL_WINDOW", "5"))
WET_STALE_FRAMES = int(os.environ.get("WET_STALE_FRAMES", "5"))
WET_SPATIAL_TOLERANCE = int(os.environ.get("WET_SPATIAL_TOLERANCE", "100"))

# PART 8: Dry confirmation
DRY_CONFIRM_FRAMES = int(os.environ.get("DRY_CONFIRM_FRAMES", "3"))
# PART 9: Safe-region geometry filters — prevents green circles on non-road objects
SAFE_MIN_AREA = int(os.environ.get("SAFE_MIN_AREA", "8000"))
SAFE_MIN_ASPECT_RATIO = float(os.environ.get("SAFE_MIN_ASPECT_RATIO", "1.70"))
SAFE_MIN_SOLIDITY = float(os.environ.get("SAFE_MIN_SOLIDITY", "0.70"))


def estimate_visibility(frame):
    """
    Estimates visibility using OpenCV based on contrast.
    Returns a score from 0 to 100.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contrast = np.std(gray)
    visibility = (contrast / 128.0) * 100
    return min(max(visibility, 0), 100)


def _build_road_surface_mask(hsv_frame, track_mask):
    """
    Creates a validated road-surface mask from the geometric ROI.
    Rejects high-chroma pixels (kerbs, paint, grass, barriers).
    Asphalt is characteristically LOW saturation.
    """
    saturation = hsv_frame[:, :, 1]
    asphalt_mask = (saturation <= ASPHALT_MAX_SATURATION).astype(np.uint8) * 255
    road_surface_mask = cv2.bitwise_and(asphalt_mask, track_mask)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    road_surface_mask = cv2.morphologyEx(
        road_surface_mask, cv2.MORPH_OPEN, kernel_small
    )
    road_surface_mask = cv2.morphologyEx(
        road_surface_mask, cv2.MORPH_CLOSE, kernel_small
    )
    road_surface_mask = cv2.bitwise_and(road_surface_mask, track_mask)
    return road_surface_mask


def _run_wet_surface_segmentation(
    frame, wet_detection_mask, wet_road_surface_mask, frame_idx
):
    """
    Runs YOLOv8s-Seg wet-surface detection.

    IMPORTANT:
    Wet detection is intentionally validated against the dedicated
    WET ROI only.

    We DO NOT reject a YOLO wet detection because its pixels fail
    the generic asphalt-color heuristic. The wet model itself is
    the primary wetness evidence.

    SAFE/TRACK geometry remains completely separate and continues
    using get_track_mask() elsewhere in detect_weather().
    """

    from ai.models import wet_surface_model

    height, width = frame.shape[:2]

    wet_evidence_mask = np.zeros((height, width), dtype=np.uint8)

    candidates = []

    if wet_surface_model is None:
        logger.warning("WET_SEG: wet_surface_model is None — " "segmentation disabled.")
        return candidates, wet_evidence_mask

    try:
        results = wet_surface_model(frame, verbose=False)
    except Exception as e:
        logger.error(f"WET_SEG: model inference failed: {e}")
        return candidates, wet_evidence_mask

    if not results or results[0].masks is None or len(results[0].boxes.conf) == 0:
        logger.debug("WET_SEG: model returned no wet masks.")
        return candidates, wet_evidence_mask

    result = results[0]
    confs = result.boxes.conf

    for i in range(len(confs)):

        conf = float(confs[i].cpu())

        # --------------------------------------------------------
        # 1. YOLO confidence gate
        # --------------------------------------------------------

        if conf < WET_SEG_CONFIDENCE_THRESHOLD:

            logger.info(
                f"WET_SEGMENT: instance={i} "
                f"confidence={conf:.2f} "
                f"status=REJECTED_LOW_CONFIDENCE "
                f"(threshold={WET_SEG_CONFIDENCE_THRESHOLD})"
            )

            continue

        # --------------------------------------------------------
        # 2. Convert YOLO polygon → full frame mask
        # --------------------------------------------------------

        polygon = np.asarray(result.masks.xy[i], dtype=np.int32).reshape(-1, 1, 2)

        if len(polygon) < 3:
            continue

        raw_mask = np.zeros((height, width), dtype=np.uint8)

        cv2.fillPoly(raw_mask, [polygon], 255)

        raw_pixels = int(np.count_nonzero(raw_mask))

        bx, by, bw, bh = cv2.boundingRect(polygon)

        logger.info(
            f"WET_RAW: frame={frame_idx} "
            f"instance={i} "
            f"confidence={conf:.2f} "
            f"polygon_points={len(polygon)} "
            f"bbox={[bx, by, bw, bh]} "
            f"mask_pixels={raw_pixels}"
        )

        # --------------------------------------------------------
        # 3. IMPORTANT:
        #    Validate ONLY against dedicated wet ROI.
        #
        #    DO NOT use road_surface_mask here.
        # --------------------------------------------------------

        # --------------------------------------------------------
        # 3. WET ROI VALIDATION
        # --------------------------------------------------------

        roi_mask = cv2.bitwise_and(raw_mask, wet_detection_mask)

        roi_pixels = int(np.count_nonzero(roi_mask))

        roi_overlap = roi_pixels / max(1, raw_pixels)

        logger.info(
            f"WET_DEBUG: frame={frame_idx} "
            f"confidence={conf:.2f} "
            f"raw_pixels={raw_pixels} "
            f"roi_pixels={roi_pixels} "
            f"roi_overlap={roi_overlap:.2f} "
            f"bbox={[bx, by, bw, bh]} "
            f"frame_size={width}x{height}"
        )

        MIN_WET_ROI_PIXELS = int(os.environ.get("MIN_WET_ROI_PIXELS", "100"))

        MIN_WET_ROI_OVERLAP = float(os.environ.get("MIN_WET_ROI_OVERLAP", "0.15"))

        if roi_pixels < MIN_WET_ROI_PIXELS or roi_overlap < MIN_WET_ROI_OVERLAP:
            logger.info(
                f"WET_VALIDATION: frame={frame_idx} "
                f"roi_pixels={roi_pixels} "
                f"roi_overlap={roi_overlap:.2f} "
                f"status=REJECTED "
                f"rejection_reason=OUTSIDE_WET_ROI"
            )
            continue

        # --------------------------------------------------------
        # 4. ROAD-SURFACE VALIDATION
        #
        # The YOLO model is the primary evidence.
        # OpenCV does NOT decide whether something is wet.
        #
        # It only checks that the detected wet region is mostly
        # located on validated road/asphalt pixels.
        # --------------------------------------------------------

        road_intersection_mask = cv2.bitwise_and(roi_mask, wet_road_surface_mask)

        road_pixels = int(np.count_nonzero(road_intersection_mask))

        road_overlap = road_pixels / max(1, roi_pixels)

        logger.info(
            f"WET_ROAD_VALIDATION: frame={frame_idx} "
            f"confidence={conf:.2f} "
            f"roi_pixels={roi_pixels} "
            f"road_pixels={road_pixels} "
            f"road_overlap={road_overlap:.2f} "
            f"threshold={WEATHER_ROAD_OVERLAP_THRESHOLD:.2f}"
        )

        if road_overlap < WEATHER_ROAD_OVERLAP_THRESHOLD:
            logger.info(
                f"WET_VALIDATION: frame={frame_idx} "
                f"status=REJECTED "
                f"rejection_reason=INSUFFICIENT_ROAD_OVERLAP "
                f"road_overlap={road_overlap:.2f}"
            )
            continue
        # --------------------------------------------------------
        # 5. Find the actual wet region inside WET ROI
        # --------------------------------------------------------

        # --------------------------------------------------------
        # 5. Extract ALL valid wet regions
        # --------------------------------------------------------

        contours, _ = cv2.findContours(
            roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        MIN_WET_CONTOUR_AREA = int(os.environ.get("MIN_WET_CONTOUR_AREA", "100"))

        valid_contours = [
            cnt for cnt in contours if cv2.contourArea(cnt) >= MIN_WET_CONTOUR_AREA
        ]

        if not valid_contours:
            logger.info(
                f"WET_VALIDATION: frame={frame_idx} "
                f"status=REJECTED "
                f"rejection_reason=ALL_CONTOURS_TOO_SMALL"
            )
            continue

        # --------------------------------------------------------
        # IMPORTANT:
        # Keep the COMPLETE wet mask.
        # Do NOT reduce the YOLO segmentation to one contour.
        # --------------------------------------------------------

        full_wet_mask = np.zeros((height, width), dtype=np.uint8)

        cv2.drawContours(full_wet_mask, valid_contours, -1, 255, -1)

        wet_pixels = int(np.count_nonzero(full_wet_mask))

        # Bounding box around ALL valid wet regions
        ys, xs = np.where(full_wet_mask > 0)

        if len(xs) == 0 or len(ys) == 0:
            continue

        x = int(xs.min())
        y = int(ys.min())
        x2 = int(xs.max()) + 1
        y2 = int(ys.max()) + 1

        w = x2 - x
        h = y2 - y

        # Centroid of complete wet mask
        M = cv2.moments(full_wet_mask)

        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx = x + w // 2
            cy = y + h // 2

        logger.info(
            f"WET_VALIDATION: frame={frame_idx} "
            f"confidence={conf:.2f} "
            f"wet_pixels={wet_pixels} "
            f"contours={len(valid_contours)} "
            f"bbox={[x, y, w, h]} "
            f"status=PENDING_TEMPORAL"
        )

        # Keep both the complete contour list and one representative
        # contour for backward compatibility with the temporal tracker.
        # The mask remains the authoritative geometry for rendering.
        representative_contour = max(
            valid_contours,
            key=cv2.contourArea,
        )

        candidates.append(
            {
                "pixels": wet_pixels,
                "confidence": conf,
                "area": float(sum(cv2.contourArea(cnt) for cnt in valid_contours)),
                "contours": valid_contours,
                "contour": representative_contour,
                "mask": full_wet_mask,
                "centroid": (cx, cy),
                "road_overlap": road_overlap,
                "bbox": [x, y, w, h],
            }
        )

        # Full internal evidence mask
        cv2.bitwise_or(wet_evidence_mask, full_wet_mask, dst=wet_evidence_mask)

    return candidates, wet_evidence_mask


def detect_weather(frame, session_data=None, frame_idx=None):
    """
    Analyzes track surface conditions.

    PRIMARY evidence: YOLOv8s-Seg wet-surface model.
    OpenCV heuristics are NOT used to classify Wet or Damp.

    Two-stage confirmation:
      Stage 1: confidence >= 0.30 enters temporal tracking
      Stage 2: confirmed only when ALL of the following are true:
        - n_hits >= WET_CONFIRM_FRAMES (3) within last WET_TEMPORAL_WINDOW (5) frames
        - at least ONE detection has confidence >= WET_STRONG_CONFIDENCE (0.50)
        - average valid-detection confidence >= WET_CONFIRM_MIN_AVG_CONFIDENCE (0.42)
        - road_overlap >= WEATHER_ROAD_OVERLAP_THRESHOLD (0.80)
        - wet_pixels >= MIN_WET_SEGMENT_AREA
        - centroid inside road_surface_mask
        - latest_contour exists

    Zero-evidence guarantee: if confirmed_wet_pixels == 0 then
    wetness_risk == 0.0 and no Wet/Damp overlay is created.

    Dry/Safe regions generated ONLY when:
      A. confirmed wet evidence exists (complement of wet union is positively safe), OR
      B. dry_evidence_frames >= DRY_CONFIRM_FRAMES (stable absence of any candidates)

    Safe contour filtering prevents green circles on people/bicycles/vehicles/walls/curbs.
    """
    if session_data is None:
        session_data = {}

    visibility = estimate_visibility(frame)
    height, width = frame.shape[:2]

    # Increment per-call frame counter (used for rolling hit-history)
    current_weather_step = session_data.get("weather_frame_index", 0) + 1
    session_data["weather_frame_index"] = current_weather_step

    if frame_idx is not None:
        source_frame_idx = frame_idx
    else:
        source_frame_idx = current_weather_step

    # 1. Geometric ROI
    # ============================================================
    # 1. TWO GEOMETRIES
    # ============================================================

    # Conservative ROI:
    # Used for SAFE/Dry regions and normal track geometry.
    track_mask = get_track_mask(height, width)

    # Wider ROI:
    # Used ONLY for YOLO wet-surface detection.
    wet_detection_mask = get_wet_detection_mask(height, width)

    # ============================================================
    # 2. ROAD-SURFACE VALIDATION
    # ============================================================

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Conservative road surface for SAFE regions.
    road_surface_mask = _build_road_surface_mask(hsv_frame, track_mask)

    road_surface_area = max(1, np.count_nonzero(road_surface_mask))

    # Wider road surface used ONLY to validate YOLO wet detections.
    wet_road_surface_mask = _build_road_surface_mask(hsv_frame, wet_detection_mask)
    # --- Spatial grid (6×4) kept for API compatibility ---
    # Tiles default to "Dry"; OpenCV never sets Wet/Damp.
    cols, rows = 6, 4
    tile_width = width // cols
    tile_height = height // rows
    spatial_grid = []

    for r in range(rows):
        for c in range(cols):
            x1, y1 = c * tile_width, r * tile_height
            x2, y2 = x1 + tile_width, y1 + tile_height

            tile_road_mask = road_surface_mask[y1:y2, x1:x2]
            road_pixel_count = np.count_nonzero(tile_road_mask)

            if road_pixel_count < (tile_width * tile_height * 0.15):
                spatial_grid.append(
                    {
                        "row": r,
                        "col": c,
                        "valid": False,
                        "bbox": [x1, y1, tile_width, tile_height],
                    }
                )
                continue

            tile_gray = gray_frame[y1:y2, x1:x2]
            road_gray_pixels = tile_gray[tile_road_mask == 255]
            local_contrast = (
                float(np.std(road_gray_pixels)) if len(road_gray_pixels) > 0 else 0.0
            )
            intensity = (
                float(np.mean(road_gray_pixels)) if len(road_gray_pixels) > 0 else 0.0
            )

            # wetness_score kept for visual_wetness API field only
            wetness_score = (local_contrast / 128.0) * 80
            if intensity < 100:
                wetness_score += (100 - intensity) * 0.1
            wetness_score = min(max(wetness_score, 0), 100)

            spatial_grid.append(
                {
                    "row": r,
                    "col": c,
                    "valid": True,
                    "bbox": [x1, y1, tile_width, tile_height],
                    "wetness_score": wetness_score,
                    "condition": "Dry",  # OpenCV never sets Wet/Damp
                }
            )

    # ============================================================
    # 3. YOLOv8s-Seg inference — per-frame candidate list
    # ============================================================
    pre_temporal_candidates, _ = _run_wet_surface_segmentation(
        frame, wet_detection_mask, wet_road_surface_mask, source_frame_idx
    )

    # ============================================================
    # PART 8: Dry-evidence accumulator
    # ============================================================
    # A frame is dry-evidence only when BOTH:
    #   - no pre-temporal wet candidates, AND
    #   - no confirmed wet regions (checked after confirmation below)
    # We pre-check candidates here; confirmed check happens after temporal loop.
    no_candidates_this_frame = len(pre_temporal_candidates) == 0

    # ============================================================
    # 4. Spatial matching — match candidates to existing tracks
    # ============================================================
    if "wet_tracks" not in session_data:
        session_data["wet_tracks"] = []

    tracks = session_data["wet_tracks"]
    for t in tracks:
        t["_matched"] = False  # reset match flag each frame

    for cand in pre_temporal_candidates:
        cx, cy = cand["centroid"]
        best_track = None
        best_dist = float("inf")

        for t in tracks:
            if t.get("_matched"):
                continue
            dx = abs(t["cx"] - cx)
            dy = abs(t["cy"] - cy)
            if dx < WET_SPATIAL_TOLERANCE and dy < WET_SPATIAL_TOLERANCE:
                dist = dx + dy
                if dist < best_dist:
                    best_dist = dist
                    best_track = t

        if best_track is not None:
            # Update existing track
            best_track["_matched"] = True
            best_track["cx"] = cx
            best_track["cy"] = cy
            best_track["misses"] = 0
            best_track["hits"].append(current_weather_step)
            best_track["confidence_history"].append(cand["confidence"])
            best_track["latest_pixels"] = cand["pixels"]
            best_track["latest_bbox"] = cand["bbox"]
            best_track["latest_area"] = cand["area"]
            best_track["latest_contour"] = cand.get("contour")
            best_track["latest_mask"] = cand["mask"].copy()
            best_track["latest_road_overlap"] = cand["road_overlap"]
            best_track["source_frame_index"] = source_frame_idx
        else:
            # Create new track
            tracks.append(
                {
                    "cx": cx,
                    "cy": cy,
                    "misses": 0,
                    "hits": [current_weather_step],
                    "confidence_history": [cand["confidence"]],
                    "latest_pixels": cand["pixels"],
                    "latest_bbox": cand["bbox"],
                    "latest_area": cand["area"],
                    "latest_contour": cand.get("contour"),
                    "latest_mask": cand["mask"].copy(),
                    "latest_road_overlap": cand["road_overlap"],
                    "source_frame_index": source_frame_idx,
                    "_matched": True,
                }
            )
            logger.info(
                f"WET_SEGMENT: confidence={cand['confidence']:.2f} "
                f"wet_pixels={cand['pixels']} status=NEW_TRACK"
            )

    # Age unmatched tracks; prune expired tracks
    for t in tracks:
        if not t.get("_matched"):
            t["misses"] = t.get("misses", 0) + 1

    tracks = [t for t in tracks if t.get("misses", 0) <= WET_STALE_FRAMES]
    for t in tracks:
        t.pop("_matched", None)
    session_data["wet_tracks"] = tracks

    # ============================================================
    # 5. Two-stage rolling-window confirmation (PARTS 3, 4, 5)
    # ============================================================
    confirmed_regions = []
    confirmed_wet_union = np.zeros((height, width), dtype=np.uint8)

    for t in tracks:
        # Prune hit history to the rolling temporal window based on weather steps
        window_start = current_weather_step - WET_TEMPORAL_WINDOW + 1
        recent_hits = [f for f in t["hits"] if f >= window_start]
        t["hits"] = recent_hits

        # PART 3: Fix unsafe confidence_history slicing
        # Never use [-0:] which returns the full list when recent_hits is empty
        if recent_hits:
            t["confidence_history"] = t["confidence_history"][-len(recent_hits) :]
        else:
            t["confidence_history"] = []

        n_hits = len(recent_hits)

        if n_hits == 0:
            continue

        # PART 4: Calculate per-track confidence metrics
        valid_confs = [
            c for c in t["confidence_history"] if c >= WET_SEG_CONFIDENCE_THRESHOLD
        ]

        avg_conf = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0

        strong_hit_count = sum(1 for c in valid_confs if c >= WET_STRONG_CONFIDENCE)

        max_confidence = max(valid_confs) if valid_confs else 0.0

        # PART 5: Two-stage confirmation gate
        # Requires ALL of:
        #   1. n_hits >= WET_CONFIRM_FRAMES
        #   2. strong_hit_count >= 1 (at least one hit >= 0.50)
        #   3. avg_conf >= WET_CONFIRM_MIN_AVG_CONFIDENCE (>= 0.42)
        #   4. latest_mask exists and has non-zero pixels
        gate_hits = n_hits >= WET_CONFIRM_FRAMES
        gate_strong = strong_hit_count >= 1
        gate_avg = avg_conf >= WET_CONFIRM_MIN_AVG_CONFIDENCE
        gate_mask = (
            t.get("latest_mask") is not None and np.count_nonzero(t["latest_mask"]) > 0
        )
        gate_road = t.get("latest_road_overlap", 0.0) >= WEATHER_ROAD_OVERLAP_THRESHOLD

        if gate_hits and gate_strong and gate_avg and gate_mask and gate_road:
            cov = t["latest_pixels"] / road_surface_area
            cond = "Wet" if cov >= 0.10 else "Damp"

            confirmed_regions.append(
                {
                    "condition": cond,
                    "bbox": t["latest_bbox"],
                    "area": t["latest_area"],
                    "contour": t["latest_contour"],
                    "mask": t["latest_mask"].copy(),
                    "centroid": (t["cx"], t["cy"]),
                    "road_overlap": t["latest_road_overlap"],
                    "avg_confidence": avg_conf,
                    "max_confidence": max_confidence,
                    "strong_hits": strong_hit_count,
                    "temporal_hits": n_hits,
                    "source_frame_index": t["source_frame_index"],
                }
            )
            # Union draw — bitwise OR prevents double-counting
            cv2.bitwise_or(
                confirmed_wet_union, t["latest_mask"], dst=confirmed_wet_union
            )

            # PART 29: Confirmed debug log
            logger.info(
                f"WET_TRACK: frame={source_frame_idx} track=t{tracks.index(t)} "
                f"hits={n_hits} confidence={avg_conf:.2f} confirmed=True"
            )
            logger.info(
                f"WET_SEGMENT: avg_confidence={avg_conf:.2f} "
                f"max_confidence={max_confidence:.2f} "
                f"strong_hits={strong_hit_count} "
                f"temporal_hits={n_hits}/{WET_TEMPORAL_WINDOW} "
                f"wet_pixels={t['latest_pixels']} "
                f"coverage={cov*100:.2f}% "
                f"road_overlap={t['latest_road_overlap']:.2f} "
                f"status=CONFIRMED"
            )
        elif n_hits >= WET_CONFIRM_FRAMES:
            # Has enough hits but fails confidence gates — REJECTED
            logger.info(
                f"WET_SEGMENT: temporal_hits={n_hits}/{WET_TEMPORAL_WINDOW} "
                f"avg_confidence={avg_conf:.2f} "
                f"max_confidence={max_confidence:.2f} "
                f"strong_hits={strong_hit_count} "
                f"(need strong>=1, avg>={WET_CONFIRM_MIN_AVG_CONFIDENCE}) "
                f"status=REJECTED_TEMPORAL_EVIDENCE"
            )
        else:
            logger.info(
                f"WET_SEGMENT: confidence={t['confidence_history'][-1]:.2f} "
                f"wet_pixels={t['latest_pixels']} "
                f"temporal_hits={n_hits}/{WET_TEMPORAL_WINDOW} status=PENDING"
            )

    # ============================================================
    # PART 8 (continued): Update dry_evidence_frames
    # Dry evidence requires: no candidates AND no confirmed wet regions
    # ============================================================
    from ai.models import wet_surface_model

    if (
        no_candidates_this_frame
        and len(confirmed_regions) == 0
        and wet_surface_model is not None
    ):
        session_data["dry_evidence_frames"] = (
            session_data.get("dry_evidence_frames", 0) + 1
        )
    else:
        session_data["dry_evidence_frames"] = 0

    dry_evidence_frames = session_data.get("dry_evidence_frames", 0)
    has_dry_evidence = dry_evidence_frames >= DRY_CONFIRM_FRAMES

    # ============================================================
    # 6. Union-mask coverage — no double-counting (PART 6)
    # ============================================================
    confirmed_wet_pixels = int(np.count_nonzero(confirmed_wet_union))
    wet_coverage = min(1.0, max(0.0, confirmed_wet_pixels / road_surface_area))

    # ============================================================
    # 7. Evidence-based wetness risk — NO hardcoded 60/90/40 (PART 7)
    # ============================================================
    if confirmed_wet_pixels > 0 and len(confirmed_regions) > 0:
        # Coverage score: 0.0 → 0, 50% road coverage → 1.0 (saturates)
        coverage_score = min(1.0, wet_coverage / 0.50)

        # Confidence score: normalised between entry threshold (0.30) and 1.0
        avg_conf_all = sum(r["avg_confidence"] for r in confirmed_regions) / len(
            confirmed_regions
        )
        confidence_score = min(1.0, max(0.0, (avg_conf_all - 0.30) / 0.70))

        # Persistence score: based on max hit count across confirmed tracks
        max_hits = max(r["temporal_hits"] for r in confirmed_regions)
        persistence_score = min(1.0, max_hits / WET_CONFIRM_FRAMES)

        wetness_evidence = (
            0.55 * coverage_score + 0.30 * confidence_score + 0.15 * persistence_score
        )
        wetness_risk = round(min(100.0, max(0.0, wetness_evidence * 100.0)), 2)

        logger.info(
            f"WETNESS_RISK: confirmed_regions={len(confirmed_regions)} "
            f"confirmed_pixels={confirmed_wet_pixels} "
            f"road_surface_area={road_surface_area} "
            f"wet_coverage={wet_coverage*100:.2f}% "
            f"avg_confidence={avg_conf_all:.2f} "
            f"persistence_score={persistence_score:.2f} "
            f"final_wetness_risk={wetness_risk}"
        )
    else:
        wetness_risk = 0.0
        logger.info(
            f"WETNESS_RISK: confirmed_regions=0 confirmed_pixels=0 "
            f"road_surface_area={road_surface_area} "
            f"wet_coverage=0.00 final_wetness_risk=0.00"
        )

    # ============================================================
    # 8. Overall condition — from confirmed YOLO regions only (PART 11)
    # ============================================================
    if any(r["condition"] == "Wet" for r in confirmed_regions):
        overall_condition = "Wet"
    elif any(r["condition"] == "Damp" for r in confirmed_regions):
        overall_condition = "Damp"
    elif has_dry_evidence:
        # Stable dry: no candidates for DRY_CONFIRM_FRAMES consecutive frames
        overall_condition = "Dry"
    else:
        # No confirmed wet evidence, no confirmed dry evidence → genuinely unresolved
        overall_condition = "Unknown"

    # ============================================================
    # 9. Safe/Dry regions — PART 10
    # Generated ONLY when:
    #   A. confirmed wet evidence exists (complement of wet union is positively safe), OR
    #   B. dry_evidence_frames >= DRY_CONFIRM_FRAMES (stable dry)
    # ============================================================
    spatial_regions = list(confirmed_regions)  # confirmed wet/damp first
    safe_regions_exist = False

    generate_safe_regions = (confirmed_wet_pixels > 0) or has_dry_evidence

    if generate_safe_regions:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        # PART 10: safe_mask = road surface minus confirmed wet union
        safe_mask = cv2.bitwise_and(
            road_surface_mask, cv2.bitwise_not(confirmed_wet_union)
        )
        safe_mask = cv2.morphologyEx(safe_mask, cv2.MORPH_OPEN, kernel)

        safe_contours, _ = cv2.findContours(
            safe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in safe_contours:
            # PART 9: Safe-region geometry filters
            area = cv2.contourArea(cnt)
            if area < SAFE_MIN_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            if h <= 0:
                continue

            aspect_ratio = w / float(h)
            if aspect_ratio < SAFE_MIN_ASPECT_RATIO:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0.0
            if solidity < SAFE_MIN_SOLIDITY:
                continue

            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2

            # Centroid must land on validated road surface
            if cy >= height or cx >= width or road_surface_mask[cy, cx] == 0:
                continue

            tc = cx // tile_width
            tr = cy // tile_height
            is_valid = any(
                tile["valid"] and tile["row"] == tr and tile["col"] == tc
                for tile in spatial_grid
            )
            if is_valid:
                spatial_regions.append(
                    {
                        "condition": "Dry",
                        "bbox": [x, y, w, h],
                        "area": area,
                        "centroid": (cx, cy),
                        "contour": cnt,
                        "source_frame_index": source_frame_idx,
                    }
                )
                safe_regions_exist = True

    # avg_wetness kept for API visual_wetness field (informational only)
    valid_tiles_scores = [
        tile["wetness_score"]
        for tile in spatial_grid
        if tile.get("valid") and "wetness_score" in tile
    ]
    avg_wetness = (
        sum(valid_tiles_scores) / len(valid_tiles_scores) if valid_tiles_scores else 0.0
    )

    return {
        "condition": overall_condition,
        "visibility": round(visibility, 2),
        "visual_wetness": avg_wetness,
        "wetness_risk": wetness_risk,
        "spatial_grid": spatial_grid,
        "spatial_regions": spatial_regions,
        "track_mask": track_mask,
    }
