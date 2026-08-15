"""
RAW Wet-Surface YOLO Diagnostic
================================

IMPORTANT:
This file is ONLY a diagnostic experiment.

It DOES NOT call:
    detect_weather()
    track_roi.py
    analysis.py
    risk_score.py
    draw_overlays()
    temporal tracking
    ROI filtering
    road-surface filtering
    contour filtering
    safe-region generation

It directly loads the SAME .pt model used by the production
wet-surface detector and creates a debug MP4 containing only
the RAW YOLO segmentation output.

Run from:
    backend/

Command:
    python debug_raw_wet_model.py uploads/wet_track.mp4

Output:
    backend/processed/raw_wet_model_debug.mp4
"""

import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ============================================================
# 1. EXACT PRODUCTION MODEL LOCATION
# ============================================================

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BACKEND_DIR,
    "models",
    "wet_surface_yolov8s_seg.pt",
)

OUTPUT_PATH = os.path.join(
    BACKEND_DIR,
    "processed",
    "raw_wet_model_debug.mp4",
)


# ============================================================
# 2. LOAD ONLY THE WET MODEL
# ============================================================


def load_raw_wet_model():

    print("=" * 70)
    print("RAW WET MODEL DIAGNOSTIC TEST")
    print("=" * 70)

    print(f"Backend directory : {BACKEND_DIR}")
    print(f"Model path        : {MODEL_PATH}")

    if not os.path.isfile(MODEL_PATH):

        print()
        print("❌ ERROR: Wet model file was not found.")
        print()
        print("Expected:")
        print(MODEL_PATH)
        print()

        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device            : {device}")
    print()
    print("Loading ONLY the wet-surface YOLO model...")

    try:

        model = YOLO(MODEL_PATH)

        model.to(device)

    except Exception as exc:

        print()
        print("❌ ERROR: Could not load wet model.")
        print(f"Reason: {exc}")

        sys.exit(1)

    print()
    print("✅ Wet-surface model loaded successfully.")
    print()
    print("=" * 70)

    return model


# ============================================================
# 3. CREATE OUTPUT VIDEO
# ============================================================


def create_writer(
    output_path,
    fps,
    width,
    height,
):

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():

        raise RuntimeError(f"Could not create output video:\n" f"{output_path}")

    return writer


# ============================================================
# 4. RAW MODEL TEST
# ============================================================


def run_test(
    input_video,
    output_video,
):

    model = load_raw_wet_model()

    print()
    print(f"Input video  : {input_video}")
    print(f"Output video : {output_video}")
    print()

    if not os.path.isfile(input_video):

        print(f"❌ ERROR: Input video not found:\n" f"{input_video}")

        sys.exit(1)

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():

        print(f"❌ ERROR: Could not open video:\n" f"{input_video}")

        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("=" * 70)
    print("VIDEO INFORMATION")
    print("=" * 70)

    print(f"Resolution : {width} x {height}")
    print(f"FPS        : {fps:.2f}")
    print(f"Frames     : {total_frames}")

    print()
    print("=" * 70)
    print("STARTING RAW YOLO TEST")
    print("=" * 70)

    print()
    print("IMPORTANT:")
    print("NO ROI")
    print("NO TEMPORAL FILTER")
    print("NO CONTOUR FILTER")
    print("NO ROAD MASK")
    print("NO CONFIDENCE REJECTION")
    print("NO SAFE REGION")
    print("NO RISK CALCULATION")
    print("NO PRODUCTION RENDERER")
    print()

    writer = create_writer(
        output_video,
        fps,
        width,
        height,
    )

    frame_index = 0

    detection_frames = 0
    total_instances = 0

    maximum_mask_pixels = 0
    maximum_mask_frame = None
    maximum_mask_bbox = None
    maximum_mask_confidence = 0.0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_index += 1

            debug_frame = frame.copy()

            # ====================================================
            # THE ONLY IMPORTANT OPERATION
            #
            # DIRECT RAW YOLO INFERENCE
            # ====================================================

            try:

                results = model(
                    frame,
                    verbose=False,
                )

            except Exception as exc:

                print(f"[Frame {frame_index}] " f"MODEL ERROR: {exc}")

                cv2.putText(
                    debug_frame,
                    "RAW YOLO MODEL ERROR",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(debug_frame)

                continue

            frame_has_detection = False

            # ====================================================
            # READ RAW YOLO SEGMENTATION
            # ====================================================

            if results:

                result = results[0]

                if result.masks is not None and result.masks.xy is not None:

                    number_of_instances = len(result.masks.xy)

                    for i in range(number_of_instances):

                        polygon_points = result.masks.xy[i]

                        if polygon_points is None:
                            continue

                        polygon = np.asarray(
                            polygon_points,
                            dtype=np.float32,
                        )

                        if polygon.ndim != 2 or polygon.shape[0] < 3:
                            continue

                        polygon = np.round(polygon).astype(np.int32)

                        polygon = polygon.reshape(
                            -1,
                            1,
                            2,
                        )

                        # =================================================
                        # RAW CONFIDENCE
                        #
                        # We intentionally DO NOT reject low confidence.
                        # =================================================

                        confidence = 0.0

                        if result.boxes is not None and len(result.boxes.conf) > i:

                            confidence = float(result.boxes.conf[i].item())

                        # =================================================
                        # CREATE RAW MASK
                        #
                        # This is ONLY the polygon returned by YOLO.
                        #
                        # NO ROI.
                        # NO MORPHOLOGY.
                        # NO CONTOUR FILTER.
                        # =================================================

                        raw_mask = np.zeros(
                            (
                                height,
                                width,
                            ),
                            dtype=np.uint8,
                        )

                        cv2.fillPoly(
                            raw_mask,
                            [polygon],
                            255,
                        )

                        mask_pixels = int(np.count_nonzero(raw_mask))

                        x, y, w, h = cv2.boundingRect(polygon)

                        frame_has_detection = True

                        detection_frames += 1
                        total_instances += 1

                        # =================================================
                        # TRACK LARGEST RAW MASK
                        # =================================================

                        if mask_pixels > maximum_mask_pixels:

                            maximum_mask_pixels = mask_pixels

                            maximum_mask_frame = frame_index

                            maximum_mask_bbox = [
                                int(x),
                                int(y),
                                int(w),
                                int(h),
                            ]

                            maximum_mask_confidence = confidence

                        # =================================================
                        # DRAW RAW YOLO MASK
                        # =================================================

                        mask_bool = raw_mask > 0

                        blue_layer = np.zeros_like(debug_frame)

                        blue_layer[:, :] = (
                            255,
                            0,
                            0,
                        )

                        if np.any(mask_bool):

                            debug_frame[mask_bool] = cv2.addWeighted(
                                debug_frame[mask_bool],
                                0.55,
                                blue_layer[mask_bool],
                                0.45,
                                0,
                            )

                        # =================================================
                        # RAW POLYGON BORDER
                        # =================================================

                        cv2.polylines(
                            debug_frame,
                            [polygon],
                            True,
                            (
                                255,
                                0,
                                0,
                            ),
                            3,
                            cv2.LINE_AA,
                        )

                        # =================================================
                        # RAW BOUNDING BOX
                        # =================================================

                        cv2.rectangle(
                            debug_frame,
                            (
                                x,
                                y,
                            ),
                            (
                                x + w,
                                y + h,
                            ),
                            (
                                255,
                                0,
                                0,
                            ),
                            2,
                        )

                        # =================================================
                        # LABEL
                        # =================================================

                        label = (
                            f"RAW YOLO "
                            f"#{i + 1} "
                            f"conf={confidence:.2f} "
                            f"pixels={mask_pixels}"
                        )

                        label_y = max(
                            25,
                            y - 8,
                        )

                        cv2.putText(
                            debug_frame,
                            label,
                            (
                                max(
                                    5,
                                    x,
                                ),
                                label_y,
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (
                                255,
                                255,
                                255,
                            ),
                            2,
                            cv2.LINE_AA,
                        )

                        # =================================================
                        # TERMINAL LOG
                        # =================================================

                        print(
                            f"[Frame {frame_index:04d}] "
                            f"instance={i} "
                            f"confidence={confidence:.3f} "
                            f"mask_pixels={mask_pixels} "
                            f"bbox="
                            f"{[x, y, w, h]}"
                        )

            # ====================================================
            # NO DETECTION
            # ====================================================

            if not frame_has_detection:

                cv2.putText(
                    debug_frame,
                    "RAW YOLO: NO MASK",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (
                        0,
                        0,
                        255,
                    ),
                    2,
                    cv2.LINE_AA,
                )

            else:

                cv2.putText(
                    debug_frame,
                    "RAW YOLO ONLY - NO ROI / NO TEMPORAL FILTER",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (
                        255,
                        255,
                        255,
                    ),
                    2,
                    cv2.LINE_AA,
                )

            # ====================================================
            # FRAME NUMBER
            # ====================================================

            cv2.putText(
                debug_frame,
                f"Frame {frame_index}/{total_frames}",
                (
                    20,
                    height - 20,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (
                    255,
                    255,
                    255,
                ),
                2,
                cv2.LINE_AA,
            )

            writer.write(debug_frame)

    finally:

        cap.release()
        writer.release()

    # ============================================================
    # FINAL SUMMARY
    # ============================================================

    print()
    print("=" * 70)
    print("RAW MODEL TEST COMPLETE")
    print("=" * 70)

    print(f"Frames processed       : " f"{frame_index}")

    print(f"Frames with detections : " f"{detection_frames}")

    print(f"Total raw instances    : " f"{total_instances}")

    print(f"Maximum mask pixels    : " f"{maximum_mask_pixels}")

    if maximum_mask_frame is not None:

        print(f"Maximum-mask frame     : " f"{maximum_mask_frame}")

        print(f"Maximum-mask bbox      : " f"{maximum_mask_bbox}")

        print(f"Maximum-mask confidence: " f"{maximum_mask_confidence:.3f}")

    else:

        print("No raw segmentation masks " "were produced.")

    print()
    print(f"DEBUG VIDEO:\n" f"{output_video}")

    print("=" * 70)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print()
        print("Usage from backend directory:")

        print()

        print("python debug_raw_wet_model.py " "uploads/wet_track.mp4")

        print()

        sys.exit(1)

    input_video = sys.argv[1]

    run_test(
        input_video,
        OUTPUT_PATH,
    )
