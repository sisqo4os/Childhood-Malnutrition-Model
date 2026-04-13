#!/usr/bin/env python3
# =========================================================
# Model   29: Childhood Malnutrition Screener
# Domain : Health & Medicine
# File   : childhood_malnutrition_screener.onnx
# Output : child_malnutrition_score
# =========================================================
# Screens children for malnutrition risk using anthropometric and feeding adequacy signals.
#
# Input features (shape [1, 5]):
#   [0] wfh_z_inv                      — 1 - weight-for-height z-score normalised
#   [1] muac_inv                       — 1 - mid-upper-arm circumference / 135mm
#   [2] feeding_frequency_inv          — 1 - meals_per_day/5
#   [3] illness_recent                 — Recent illness episode 0 or 1
#   [4] dietary_diversity_inv          — 1 - food_groups_consumed/8
#
# Score < 0.5 → ADEQUATE ✅
# Score ≥ 0.5 → MALNUTRITION RISK 🔴
#
# Run : py run_childhood_malnutrition_screener.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "childhood_malnutrition_screener.onnx")

print(f"\nLoading childhood_malnutrition_screener.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "MALNUTRITION RISK 🔴" if score >= 0.5 else "ADEQUATE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Childhood Malnutrition Screener — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Well-nourished child", "values": [0.1, 0.1, 0.0, 0.0, 0.1], "expected": "ADEQUATE"},
    {"label": "Severely malnourished", "values": [0.9, 0.9, 0.7, 1.0, 0.8], "expected": "MALNUTRITION RISK"},
    {"label": "Moderate risk", "values": [0.5, 0.5, 0.5, 0.0, 0.5], "expected": "MALNUTRITION RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: wfh_z_inv, muac_inv, feeding_frequency_inv, illness_recent, dietary_diversity_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
