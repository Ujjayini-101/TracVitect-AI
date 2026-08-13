import os
import cv2
import numpy as np
import logging
from ai import models
from ai.track_roi import get_track_mask

logger = logging.getLogger(__name__)

# Configurable constants
POTHOLE_CONFIDENCE = float(os.environ.get('POTHOLE_CONFIDENCE', '0.40'))
CRACK_CONFIDENCE = float(os.environ.get('CRACK_CONFIDENCE', '0.25'))

def detect_road_damage(frame, frame_idx=0):
    """
    Detects cracks and potholes using the specialized YOLOv8s road-damage model.
    Receives frame_idx for diagnostic logging.
    Returns a list of detected damages with bounding boxes and confidence.
    """
    damage_list = []
    
    if models.road_damage_model is None:
        return damage_list
        
    try:
        height, width = frame.shape[:2]
        
        # 1. Get F1 track mask
        track_mask = get_track_mask(height, width)
        overlap_threshold = float(os.environ.get('ROAD_DAMAGE_ROI_OVERLAP', '0.30'))
        
        # 2. FULL FRAME YOLOv8s inference
        results = models.road_damage_model(frame, verbose=False)
        
        raw_count = 0
        accepted_count = 0
        
        logger.info(f"ROAD_DAMAGE Inference on Frame {frame_idx}:")
        
        for result in results:
            boxes = result.boxes
            raw_count += len(boxes)
            for box in boxes:
                # Bounding box on the full image
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
                
                # 3. Box safety clamping
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                w = max(0, min(w, width - x))
                h = max(0, min(h, height - y))
                
                if w <= 0 or h <= 0:
                    continue
                
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                original_label = models.road_damage_model.names[cls_id]
                
                # 4. Class mapping
                app_type = None
                if cls_id in [0, 1, 2]:
                    app_type = "Crack"
                    if conf < CRACK_CONFIDENCE:
                        logger.info(f"  -> Rejected: {original_label} conf={conf:.2f} (Below Crack Threshold {CRACK_CONFIDENCE})")
                        continue
                elif cls_id == 3:
                    app_type = "Pothole"
                    if conf < POTHOLE_CONFIDENCE:
                        logger.info(f"  -> Rejected: {original_label} conf={conf:.2f} (Below Pothole Threshold {POTHOLE_CONFIDENCE})")
                        continue
                else:
                    logger.info(f"  -> Rejected: {original_label} conf={conf:.2f} (Ignored class)")
                    continue
                
                # 5. ROI Validation - Spatial Overlap with F1 Track
                bbox_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.rectangle(bbox_mask, (x, y), (x + w, y + h), 255, -1)
                
                intersection = cv2.bitwise_and(bbox_mask, track_mask)
                intersection_area = np.count_nonzero(intersection)
                bbox_area = w * h
                
                overlap_ratio = intersection_area / bbox_area if bbox_area > 0 else 0
                
                if overlap_ratio < overlap_threshold:
                    logger.info(f"  -> Rejected: {app_type} conf={conf:.2f} (Overlap {overlap_ratio:.2f} < threshold {overlap_threshold})")
                    continue
                    
                accepted_count += 1
                logger.info(f"  -> Accepted: {app_type} conf={conf:.2f} bbox=[{x}, {y}, {w}, {h}]")
                
                damage_list.append({
                    "type": app_type,
                    "original_label": original_label,
                    "bbox": [x, y, w, h],
                    "confidence": round(conf * 100, 2)
                })
        
        if raw_count == 0:
            logger.info(f"ROAD_DAMAGE: raw=0 accepted=0")
        else:
            logger.info(f"ROAD_DAMAGE: raw={raw_count} accepted={accepted_count}")
                    
    except Exception as e:
        logger.error(f"Error in YOLO road-damage detection: {e}", exc_info=True)
        
    return damage_list
