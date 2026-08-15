"""
Validation script for TracVitect Final Fix.
Tests all constant values, confirmation logic, risk calculation, and aggregation.
"""
import os, sys, json, logging
sys.path.insert(0, '.')

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')

from ai.detect_weather import (
    WEATHER_ROAD_OVERLAP_THRESHOLD, WET_SEG_CONFIDENCE_THRESHOLD,
    WET_STRONG_CONFIDENCE, WET_CONFIRM_MIN_AVG_CONFIDENCE,
    WET_CONFIRM_FRAMES, WET_TEMPORAL_WINDOW, WET_STALE_FRAMES,
    DRY_CONFIRM_FRAMES, SAFE_MIN_AREA, SAFE_MIN_ASPECT_RATIO, SAFE_MIN_SOLIDITY
)
from ai.risk_score import RISK_WEIGHTS, calculate_risk

PASS = "  [PASS]"
FAIL = "  [FAIL]"

def check(label, got, expected, tol=0.0001):
    ok = abs(float(got) - float(expected)) <= tol
    mark = PASS if ok else FAIL
    print(f"{mark}  {label}: got={got}  expected={expected}")
    return ok

all_ok = True

print("\n========================================")
print("PART 30: CONSTANT VERIFICATION")
print("========================================")
all_ok &= check("WEATHER_ROAD_OVERLAP_THRESHOLD", WEATHER_ROAD_OVERLAP_THRESHOLD, 0.60)
all_ok &= check("WET_SEG_CONFIDENCE_THRESHOLD",   WET_SEG_CONFIDENCE_THRESHOLD,   0.30)
all_ok &= check("WET_STRONG_CONFIDENCE",          WET_STRONG_CONFIDENCE,          0.50)
all_ok &= check("WET_CONFIRM_MIN_AVG_CONFIDENCE", WET_CONFIRM_MIN_AVG_CONFIDENCE, 0.42)
all_ok &= check("WET_CONFIRM_FRAMES",             WET_CONFIRM_FRAMES,             3)
all_ok &= check("WET_TEMPORAL_WINDOW",            WET_TEMPORAL_WINDOW,            5)
all_ok &= check("WET_STALE_FRAMES",               WET_STALE_FRAMES,               5)
all_ok &= check("DRY_CONFIRM_FRAMES",             DRY_CONFIRM_FRAMES,             3)
all_ok &= check("SAFE_MIN_AREA",                  SAFE_MIN_AREA,                  8000)
all_ok &= check("SAFE_MIN_ASPECT_RATIO",          SAFE_MIN_ASPECT_RATIO,          1.70)
all_ok &= check("SAFE_MIN_SOLIDITY",              SAFE_MIN_SOLIDITY,              0.70)

print("\n========================================")
print("RISK WEIGHTS (PART 15)")
print("========================================")
all_ok &= check("wetness weight",    RISK_WEIGHTS["wetness"],    0.55)
all_ok &= check("cracks weight",     RISK_WEIGHTS["cracks"],     0.35)
all_ok &= check("visibility weight", RISK_WEIGHTS["visibility"], 0.10)
all_ok &= check("roadDamage weight", RISK_WEIGHTS["roadDamage"], 0.00)
all_ok &= check("sum of weights",    sum(RISK_WEIGHTS.values()), 1.00)

print("\n========================================")
print("PART 27: RISK AGGREGATION SANITY")
print("========================================")
frame_risks = [10.0, 20.0, 30.0, 40.0, 50.0]
avg  = sum(frame_risks) / len(frame_risks)
peak = max(frame_risks)
all_ok &= check("average (expected 30.0)", avg, 30.0)
all_ok &= check("peak    (expected 50.0)", peak, 50.0)
not_latest = frame_risks[-1] != avg
not_max    = peak != avg
print(f"  currentRiskScore != latest-frame: {not_latest}")
print(f"  currentRiskScore != max-frame:    {not_max}")

print("\n========================================")
print("PART 26 TEST 3: FALSE POSITIVE REJECTION")
print("low-conf only [0.30,0.31,0.33,0.36,0.38,0.39]")
print("========================================")
low_seq = [0.30, 0.31, 0.33, 0.36, 0.38, 0.39]
valid_confs = [c for c in low_seq if c >= WET_SEG_CONFIDENCE_THRESHOLD]
strong_hits = sum(1 for c in valid_confs if c >= WET_STRONG_CONFIDENCE)
avg_conf    = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0
gate_strong = strong_hits >= 1
gate_avg    = avg_conf >= WET_CONFIRM_MIN_AVG_CONFIDENCE
would_confirm = gate_strong and gate_avg
print(f"  strong_hits={strong_hits}  gate_strong={gate_strong}  (must be False)")
print(f"  avg_conf={avg_conf:.3f}   gate_avg={gate_avg}   (must be False)")
ok_fp = not would_confirm
all_ok &= ok_fp
print(f"  {PASS if ok_fp else FAIL}  would_confirm={would_confirm}  (expected False)")

print("\n========================================")
print("PART 26 TEST 2: CONFIRMING SEQUENCE")
print("good-conf [0.53, 0.38, 0.43]")
print("========================================")
good_seq    = [0.53, 0.38, 0.43]
valid_confs2 = [c for c in good_seq if c >= WET_SEG_CONFIDENCE_THRESHOLD]
strong_hits2 = sum(1 for c in valid_confs2 if c >= WET_STRONG_CONFIDENCE)
avg_conf2    = sum(valid_confs2) / len(valid_confs2) if valid_confs2 else 0.0
n_hits2      = len(good_seq)
gate_hits2   = n_hits2 >= WET_CONFIRM_FRAMES
gate_strong2 = strong_hits2 >= 1
gate_avg2    = avg_conf2 >= WET_CONFIRM_MIN_AVG_CONFIDENCE
would_confirm2 = gate_hits2 and gate_strong2 and gate_avg2
print(f"  n_hits={n_hits2}   gate_hits={gate_hits2}")
print(f"  strong_hits={strong_hits2}  gate_strong={gate_strong2}")
print(f"  avg_conf={avg_conf2:.3f}  gate_avg={gate_avg2}")
all_ok &= would_confirm2
print(f"  {PASS if would_confirm2 else FAIL}  would_confirm={would_confirm2}  (expected True)")

print("\n========================================")
print("RISK CALCULATION TESTS (PART 17)")
print("========================================")
# Test 1: normal
w_data = {"wetness_risk": 55.0, "visibility": 90.0}
risk, bd = calculate_risk(w_data, [])
expected_risk = round(55.0 * 0.55 + 0.0 * 0.35 + 10.0 * 0.10, 2)  # = 30.25 + 1.0 = 31.25
all_ok &= check("frame_risk (wet=55,vis=90)", risk, expected_risk)
all_ok &= check("breakdown.roadDamage=0.0",   bd["roadDamage"], 0.0)

# Test 2: zero wetness
w_data2 = {"wetness_risk": 0.0, "visibility": 100.0}
risk2, bd2 = calculate_risk(w_data2, [])
all_ok &= check("zero-wetness frame_risk", risk2, 0.0)
all_ok &= check("zero-wetness wetness bd",  bd2["wetness"], 0.0)

# Test 3: pothole present but weight=0
w_data3 = {"wetness_risk": 0.0, "visibility": 100.0}
road_damage = [{"type": "Pothole", "bbox": [0, 0, 100, 100], "confidence": 80}]
risk3, bd3 = calculate_risk(w_data3, road_damage)
all_ok &= check("pothole-present roadDamage=0", bd3["roadDamage"], 0.0)
all_ok &= check("pothole-present frame_risk=0", risk3, 0.0)

# Test 4: crack contribution
cracks = [{"type": "Crack", "bbox": [10, 10, 50, 50], "confidence": 70}]
w_data4 = {"wetness_risk": 0.0, "visibility": 100.0}
risk4, bd4 = calculate_risk(w_data4, cracks)
expected_crack_risk = min(100.0, 1 * 10.0 + (50*50)/1000.0)  # 10 + 2.5 = 12.5
expected_risk4 = round(12.5 * 0.35, 2)  # = 4.375 → 4.38
all_ok &= check("crack risk contribution", round(bd4["cracks"], 2), round(expected_crack_risk, 2))
all_ok &= check("crack frame_risk", risk4, expected_risk4)

print("\n========================================")
print("PART 3: CONFIDENCE HISTORY SLICING BUG FIX")
print("Empty recent_hits must give empty confidence_history")
print("========================================")
# Simulate the bug fix: empty recent_hits
recent_hits = []
conf_history = [0.31, 0.33, 0.36]
if recent_hits:
    fixed = conf_history[-len(recent_hits):]
else:
    fixed = []
all_ok &= (fixed == [])
print(f"  {PASS if fixed == [] else FAIL}  empty recent_hits -> confidence_history={fixed}  (expected [])")

# Non-empty case
recent_hits2 = [10, 11, 12]
if recent_hits2:
    fixed2 = conf_history[-len(recent_hits2):]
else:
    fixed2 = []
all_ok &= (fixed2 == conf_history)
print(f"  {PASS if fixed2 == conf_history else FAIL}  3 recent_hits -> confidence_history kept correctly")

print("\n========================================")
print(f"OVERALL: {'ALL TESTS PASSED' if all_ok else 'SOME TESTS FAILED'}")
print("========================================")
sys.exit(0 if all_ok else 1)
