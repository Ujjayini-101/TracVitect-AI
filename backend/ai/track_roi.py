import os
import cv2
import numpy as np


def get_track_mask(height, width):
    """
    Original F1 onboard-camera racing-surface ROI.

    This ROI is intentionally kept conservative because it is also
    used by SAFE/Dry region generation and road-damage validation.
    Do NOT widen this ROI for wet detection.
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    top_y_pct = float(os.environ.get('F1_ROI_TOP_Y', '0.14'))
    bottom_y_pct = float(os.environ.get('F1_ROI_BOTTOM_Y', '0.35'))

    top_left_x_pct = float(os.environ.get('F1_ROI_TOP_LEFT_X', '0.32'))
    top_right_x_pct = float(os.environ.get('F1_ROI_TOP_RIGHT_X', '0.68'))

    bottom_left_x_pct = float(
        os.environ.get('F1_ROI_BOTTOM_LEFT_X', '0.16')
    )
    bottom_right_x_pct = float(
        os.environ.get('F1_ROI_BOTTOM_RIGHT_X', '0.84')
    )

    top_y = int(height * top_y_pct)
    bottom_y = int(height * bottom_y_pct)

    top_left_x = int(width * top_left_x_pct)
    top_right_x = int(width * top_right_x_pct)

    bottom_left_x = int(width * bottom_left_x_pct)
    bottom_right_x = int(width * bottom_right_x_pct)

    pts = np.array([[
        [top_left_x, top_y],
        [top_right_x, top_y],
        [bottom_right_x, bottom_y],
        [bottom_left_x, bottom_y]
    ]], dtype=np.int32)

    cv2.fillPoly(mask, pts, 255)

    return mask


def get_wet_detection_mask(height, width):
    """
    Wider ROI used ONLY by wet-surface detection.

    It is deliberately separate from get_track_mask() so that
    expanding the wet detection region does not cause the SAFE
    tracker circle to expand outside the actual racing surface.

    This geometry covers the left-side wet detections seen in the
    supplied video around x=0..159 and y≈280..350 while still
    narrowing toward the lower frame.
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    top_y_pct = float(os.environ.get('WET_ROI_TOP_Y', '0.14'))
    bottom_y_pct = float(os.environ.get('WET_ROI_BOTTOM_Y', '1.00'))

    # Wider at the top/left because the YOLO wet detections appear
    # around x=0..159 in the supplied video.
    top_left_x_pct = float(
        os.environ.get('WET_ROI_TOP_LEFT_X', '0.00')
    )
    top_right_x_pct = float(
        os.environ.get('WET_ROI_TOP_RIGHT_X', '0.90')
    )

    bottom_left_x_pct = float(
        os.environ.get('WET_ROI_BOTTOM_LEFT_X', '0.10')
    )
    bottom_right_x_pct = float(
        os.environ.get('WET_ROI_BOTTOM_RIGHT_X', '0.90')
    )

    top_y = int(height * top_y_pct)
    bottom_y = int(height * bottom_y_pct)

    top_left_x = int(width * top_left_x_pct)
    top_right_x = int(width * top_right_x_pct)

    bottom_left_x = int(width * bottom_left_x_pct)
    bottom_right_x = int(width * bottom_right_x_pct)

    pts = np.array([[
        [top_left_x, top_y],
        [top_right_x, top_y],
        [bottom_right_x, bottom_y],
        [bottom_left_x, bottom_y]
    ]], dtype=np.int32)

    cv2.fillPoly(mask, pts, 255)

    return mask