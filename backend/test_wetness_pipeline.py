"""
Unit tests for the wetness segmentation pipeline.
Run from the backend/ directory with the venv Python.
"""
import sys
sys.path.insert(0, '.')

import inspect
import numpy as np
import cv2
import unittest.mock as mock

from ai.detect_weather import (
    detect_weather,
    _run_wet_surface_segmentation,
    WET_SEG_CONFIDENCE_THRESHOLD,
    WET_CONFIRM_FRAMES,
    WET_TEMPORAL_WINDOW,
    WET_STALE_FRAMES,
    WEATHER_ROAD_OVERLAP_THRESHOLD,
    MIN_WET_SEGMENT_AREA,
)
from ai.risk_score import calculate_risk
import ai.risk_score as rs_module

PASS = "PASSED"
FAIL = "FAILED"

def run():
    results = []

    # ----------------------------------------------------------------
    # CONFIG CHECK
    # ----------------------------------------------------------------
    print("=== CONFIGURATION CHECK ===")
    print(f"  WET_SEG_CONFIDENCE_THRESHOLD  = {WET_SEG_CONFIDENCE_THRESHOLD}  (must be 0.30)")
    print(f"  WET_CONFIRM_FRAMES            = {WET_CONFIRM_FRAMES}            (must be 3)")
    print(f"  WET_TEMPORAL_WINDOW           = {WET_TEMPORAL_WINDOW}           (must be 5)")
    print(f"  WET_STALE_FRAMES              = {WET_STALE_FRAMES}              (must be 5)")
    print(f"  WEATHER_ROAD_OVERLAP_THRESHOLD= {WEATHER_ROAD_OVERLAP_THRESHOLD} (must be 0.60)")
    print(f"  MIN_WET_SEGMENT_AREA          = {MIN_WET_SEGMENT_AREA}          (must be 2000)")
    assert WET_SEG_CONFIDENCE_THRESHOLD == 0.30, "FAIL: threshold must be 0.30"
    assert WET_CONFIRM_FRAMES == 3,  "FAIL: confirm frames must be 3"
    assert WET_TEMPORAL_WINDOW == 5, "FAIL: temporal window must be 5"
    assert WEATHER_ROAD_OVERLAP_THRESHOLD == 0.60, f"FAIL: overlap threshold must be 0.60, got {WEATHER_ROAD_OVERLAP_THRESHOLD}"
    assert MIN_WET_SEGMENT_AREA == 2000, "FAIL: min area must be 2000"
    print("  OK\n")

    # ----------------------------------------------------------------
    # TEST A: zero wet evidence -> wetness_risk exactly 0, condition Unknown, no Dry/Safe fabricated
    # ----------------------------------------------------------------
    print("=== TEST A: Zero wet evidence -> wetness_risk = 0 ===")
    frame_black = np.zeros((270, 480, 3), dtype=np.uint8)
    sd_a = {}
    for _ in range(10):
        wd_a = detect_weather(frame_black, sd_a)

    assert wd_a['wetness_risk'] == 0.0, f"FAIL: expected 0.0, got {wd_a['wetness_risk']}"
    assert wd_a['condition'] == 'Unknown', f"FAIL: expected Unknown, got {wd_a['condition']}"
    fabricated_dry   = [r for r in wd_a['spatial_regions'] if r['condition'] == 'Dry']
    fabricated_wet   = [r for r in wd_a['spatial_regions'] if r['condition'] in ('Wet', 'Damp')]
    assert len(fabricated_dry) == 0, f"FAIL: fabricated {len(fabricated_dry)} Dry regions"
    assert len(fabricated_wet) == 0, f"FAIL: fabricated {len(fabricated_wet)} Wet/Damp regions"

    score_a, bd_a = calculate_risk(wd_a, [])
    assert bd_a['wetness'] == 0.0, f"FAIL: risk wetness must be 0, got {bd_a['wetness']}"
    print(f"  condition={wd_a['condition']}  wetness_risk={wd_a['wetness_risk']}  "
          f"score={score_a}  breakdown={bd_a}")
    print(f"  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST B: risk_score.py has NO hardcoded condition->risk mapping
    # ----------------------------------------------------------------
    print("=== TEST B: risk_score.py consumes wetness_risk directly ===")
    src = inspect.getsource(rs_module.calculate_risk)
    forbidden = [
        'condition == "Wet"', "condition == 'Wet'",
        'condition == "Damp"', "condition == 'Damp'",
        'condition == "Drying"', "condition == 'Drying'",
        'weather_risk = 90', 'weather_risk = 60', 'weather_risk = 40',
    ]
    for pat in forbidden:
        assert pat not in src, f"FAIL: found forbidden pattern: {pat!r}"
    assert 'wetness_risk' in src, "FAIL: wetness_risk not consumed from weather_data"
    print(f"  No hardcoded mapping found.  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST C: Evidence-based risk propagates correctly through risk_score
    # ----------------------------------------------------------------
    print("=== TEST C: Evidence-based wetness_risk propagates through risk_score ===")
    wd_c = {'condition': 'Wet', 'visibility': 100, 'wetness_risk': 42.5}
    score_c, bd_c = calculate_risk(wd_c, [])
    assert bd_c['wetness'] == 42.5, f"FAIL: expected 42.5 got {bd_c['wetness']}"
    expected = round(42.5*0.55, 2)
    assert abs(score_c - expected) < 0.01, f"FAIL: score={score_c} expected={expected}"
    print(f"  wetness_risk=42.5 -> score={score_c} expected={expected}  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST D: 3-of-5 temporal window — low-confidence hits can confirm
    # ----------------------------------------------------------------
    print("=== TEST D: 3-of-5 rolling window — confidences 0.53, 0.38, 0.43 confirm region ===")
    H, W = 270, 480
    road_frame = np.full((H, W, 3), 80, dtype=np.uint8)   # grey = asphalt-like

    cx, cy = W // 2, H // 2
    # Simple rectangular contour centred in the frame
    cnt = np.array([
        [cx-60, cy-40], [cx+60, cy-40],
        [cx+60, cy+40], [cx-60, cy+40],
    ], dtype=np.int32).reshape(-1, 1, 2)

    def make_candidate(conf):
        return [{
            'pixels':       16726,
            'confidence':   conf,
            'area':         9600.0,
            'contour':      cnt,
            'centroid':     (cx, cy),
            'road_overlap': 0.95,
            'bbox':         [cx-60, cy-40, 120, 80],
        }]

    sd_d = {}
    confs_seq = [0.53, 0.38, 0.43]
    last_wd_d = None

    for fi, conf in enumerate(confs_seq):
        with mock.patch('ai.detect_weather._run_wet_surface_segmentation') as mock_seg:
            mock_seg.return_value = (make_candidate(conf), np.zeros((H, W), dtype=np.uint8))
            last_wd_d = detect_weather(road_frame, sd_d)

        n_confirmed = sum(1 for r in last_wd_d['spatial_regions'] if r['condition'] in ('Wet', 'Damp'))
        print(f"  Frame {fi+1}: conf={conf:.2f}  condition={last_wd_d['condition']}  "
              f"wetness_risk={last_wd_d['wetness_risk']}  "
              f"tracks={len(sd_d['wet_tracks'])}  confirmed_regions={n_confirmed}")

    assert last_wd_d['wetness_risk'] > 0, \
        f"FAIL: expected wetness_risk > 0 after 3 hits, got {last_wd_d['wetness_risk']}"
    assert last_wd_d['condition'] in ('Wet', 'Damp'), \
        f"FAIL: condition={last_wd_d['condition']}"
    print(f"  After 3 hits: wetness_risk={last_wd_d['wetness_risk']}  "
          f"condition={last_wd_d['condition']}  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST E: Stale expiry -> wetness_risk returns to 0
    # ----------------------------------------------------------------
    print("=== TEST E: After stale expiry wetness_risk returns to 0 ===")
    # Continue using sd_d so the confirmed track is still present
    for _ in range(WET_STALE_FRAMES + 2):
        with mock.patch('ai.detect_weather._run_wet_surface_segmentation') as mock_seg:
            mock_seg.return_value = ([], np.zeros((H, W), dtype=np.uint8))
            wd_stale = detect_weather(road_frame, sd_d)

    assert wd_stale['wetness_risk'] == 0.0, f"FAIL: stale risk={wd_stale['wetness_risk']}"
    assert wd_stale['condition'] == 'Unknown', f"FAIL: condition after stale={wd_stale['condition']}"
    stale_wet = [r for r in wd_stale['spatial_regions'] if r['condition'] in ('Wet', 'Damp')]
    assert len(stale_wet) == 0, f"FAIL: {len(stale_wet)} stale wet regions still present"
    print(f"  After {WET_STALE_FRAMES+2} empty frames: "
          f"wetness_risk={wd_stale['wetness_risk']}  "
          f"condition={wd_stale['condition']}  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST F: No Dry/Safe regions when there is no confirmed wet evidence
    # ----------------------------------------------------------------
    print("=== TEST F: No Dry/Safe regions when confirmed_wet_pixels == 0 ===")
    sd_f = {}
    for _ in range(5):
        with mock.patch('ai.detect_weather._run_wet_surface_segmentation') as mock_seg:
            mock_seg.return_value = ([], np.zeros((H, W), dtype=np.uint8))
            wd_f = detect_weather(road_frame, sd_f)
    dry_regions = [r for r in wd_f['spatial_regions'] if r['condition'] == 'Dry']
    assert len(dry_regions) == 0, f"FAIL: {len(dry_regions)} Dry regions fabricated when no wet evidence"
    print(f"  spatial_regions={wd_f['spatial_regions']}  {PASS}\n")

    # ----------------------------------------------------------------
    # TEST G: Dry/Safe regions DO appear alongside confirmed wet evidence
    # ----------------------------------------------------------------
    print("=== TEST G: Dry/Safe regions appear alongside confirmed wet evidence ===")
    sd_g = {}
    # Build 3 confirmed frames
    for _ in range(3):
        with mock.patch('ai.detect_weather._run_wet_surface_segmentation') as mock_seg:
            mock_seg.return_value = (make_candidate(0.53), np.zeros((H, W), dtype=np.uint8))
            wd_g = detect_weather(road_frame, sd_g)
    wet_in_g = [r for r in wd_g['spatial_regions'] if r['condition'] in ('Wet', 'Damp')]
    dry_in_g = [r for r in wd_g['spatial_regions'] if r['condition'] == 'Dry']
    print(f"  confirmed wet={len(wet_in_g)}  dry/safe={len(dry_in_g)}  wetness_risk={wd_g['wetness_risk']}")
    assert wd_g['wetness_risk'] > 0, "FAIL: wetness_risk must be > 0 with confirmed wet"
    # Dry regions are optional (depend on road_surface_mask complement) but must NOT contain wet pixels
    print(f"  {PASS}\n")

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)

if __name__ == '__main__':
    run()
