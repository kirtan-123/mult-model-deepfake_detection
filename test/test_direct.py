"""
Direct test of the detection pipeline
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from app.routes import call_sightengine_api, verify_prediction_with_api
from app.model import predict_image as predict_model_1
from app.model_3 import predict_image as predict_model_3
import re

test_image = "game/real/real_9967.jpg"

print(f"\n{'='*80}")
print(f"🔍 PROCESSING: {test_image}")
print(f"{'='*80}")

print(f"\n{'─'*80}")
print("📊 RUNNING ALL DETECTION SYSTEMS...")
print(f"{'─'*80}")

# Model 1
print("\n🤖 [1/3] Model 1 (BeIT Vision Transformer)...")
result_1 = predict_model_1(test_image)
print(f"     → {result_1}")

# Model 3
print("\n🤖 [2/3] Model 3 (Deep-Fake-Detector-v2)...")
result_3 = predict_model_3(test_image)
print(f"     → {result_3}")

# Sightengine API
print("\n🔐 [3/3] Sightengine API (Verification Layer)...")
api_label, api_score = call_sightengine_api(test_image)
if api_label:
    print(f"     → {api_label} (deepfake score: {api_score:.4f})")
else:
    print(f"     → ❌ API call failed")

def parse_result(result_str):
    label = "Fake" if "Fake" in result_str or "FAKE" in result_str else "Real"
    try:
        match = re.search(r'(\d+\.?\d*)%', result_str)
        confidence = float(match.group(1)) if match else 50.0
    except:
        confidence = 50.0
    return label, confidence

label_1, conf_1 = parse_result(result_1)
label_3, conf_3 = parse_result(result_3)

print(f"\n{'─'*80}")
print("🔍 VERIFICATION LOGIC (Comparing against API result)...")
print(f"{'─'*80}")
print(f"Model 1 (BeIT):     {label_1} ({conf_1:.2f}%)")
print(f"Model 3 (DFD-v2):   {label_3} ({conf_3:.2f}%)")
api_score_str = f"{api_score:.4f}" if api_score is not None else "N/A"
print(f"API Result:         {api_label if api_label else '❌ FAILED'} ({api_score_str})")

final_label, final_confidence, selected_model, verification_status = verify_prediction_with_api(
    label_1, conf_1, label_3, conf_3, api_label, api_score
)

print(f"\n✅ FINAL DECISION: {selected_model}")
print(f"   Prediction: {final_label} ({final_confidence:.2f}%)")
print(f"   Status: {verification_status}")
print(f"{'='*80}\n")
