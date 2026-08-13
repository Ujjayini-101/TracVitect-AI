import os
import cv2
import numpy as np

def get_track_mask(height, width):
    """
    Returns an F1 onboard camera-specific track mask representing the racing surface.
    Coordinates are configurable via environment variables with defaults for a typical F1 view.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Defaults matching the provided 1920x1080 F1 video
    top_y_pct = float(os.environ.get('F1_ROI_TOP_Y', '0.14'))
    bottom_y_pct = float(os.environ.get('F1_ROI_BOTTOM_Y', '0.35'))
    
    top_left_x_pct = float(os.environ.get('F1_ROI_TOP_LEFT_X', '0.32'))
    top_right_x_pct = float(os.environ.get('F1_ROI_TOP_RIGHT_X', '0.68'))
    bottom_left_x_pct = float(os.environ.get('F1_ROI_BOTTOM_LEFT_X', '0.16'))
    bottom_right_x_pct = float(os.environ.get('F1_ROI_BOTTOM_RIGHT_X', '0.84'))
    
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
