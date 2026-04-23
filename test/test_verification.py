"""
Test script to verify the API integration works correctly.
Tests a few images from the game folder through the verification system.
"""

import sys
import os

# Add app to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from app.model import predict_image as predict_model_1
from app.model_3 import predict_image as predict_model_3
import requests
import re
import time

# Sightengine API credentials
SIGHTENGINE_USER = "192492570"
SIGHTENGINE_SECRET = "Q7p2YpApBoafb7L24PkDyRXC3DWGAuBt"
SIGHTENGINE_ENDPOINT = "https://api.sightengine.com/1.0/check.json"


def call_sightengine_api(image_path):
    """Call Sightengine API for deepfake detection."""
    try:
        with open(image_path, 'rb') as f:
            files = {'media': f}
            params = {
                'models': 'deepfake',
                'api_user': SIGHTENGINE_USER,
                'api_secret': SIGHTENGINE_SECRET
            }
            response = requests.post(SIGHTENGINE_ENDPOINT, files=files, data=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data.get('status') == 'success':
                deepfake_score = float(data.get('type', {}).get('deepfake', 0.0))
                label = 'Fake' if deepfake_score >= 0.5 else 'Real'
                return label, deepfake_score
            else:
                error_msg = data.get('error', {}).get('message', 'Unknown error')
                print(f"API Error: {error_msg}")
                return None, None
    except Exception as e:
        print(f"❌ API Error: {str(e)}")
        return None, None


def verify_prediction_with_api(label_1, conf_1, label_3, conf_3, api_label, api_score):
    """Verify predictions against API result."""
    if api_label is None:
        if conf_1 >= conf_3:
            return label_1, conf_1, "Model 1 (BeIT)", "API_UNAVAILABLE"
        else:
            return label_3, conf_3, "Model 3 (DFD-v2)", "API_UNAVAILABLE"
    
    model_1_matches_api = (label_1 == api_label)
    model_3_matches_api = (label_3 == api_label)
    
    if model_1_matches_api and model_3_matches_api:
        if conf_1 >= conf_3:
            return label_1, conf_1, "Model 1 (BeIT)", "BOTH_MATCH_API"
        else:
            return label_3, conf_3, "Model 3 (DFD-v2)", "BOTH_MATCH_API"
    
    elif model_1_matches_api:
        return label_1, conf_1, "Model 1 (BeIT)", "MODEL_1_VERIFIED"
    
    elif model_3_matches_api:
        return label_3, conf_3, "Model 3 (DFD-v2)", "MODEL_3_VERIFIED"
    
    else:
        if conf_1 >= conf_3:
            return label_1, conf_1, "Model 1 (BeIT)", "NO_MATCH_HIGHCONF"
        else:
            return label_3, conf_3, "Model 3 (DFD-v2)", "NO_MATCH_HIGHCONF"


def parse_result(result_str):
    """Extract label and confidence from result string."""
    label = "Fake" if "Fake" in result_str or "FAKE" in result_str else "Real"
    try:
        match = re.search(r'(\d+\.?\d*)%', result_str)
        confidence = float(match.group(1)) if match else 50.0
    except:
        confidence = 50.0
    return label, confidence


def test_image(image_path, true_label):
    """Test a single image through the full verification pipeline."""
    filename = os.path.basename(image_path)
    print(f"\n{'='*80}")
    print(f"Testing: {filename} (True label: {true_label.upper()})")
    print(f"{'='*80}")
    
    # Get predictions
    print("🤖 Model 1 (BeIT)...", end=" ", flush=True)
    result_1 = predict_model_1(image_path)
    label_1, conf_1 = parse_result(result_1)
    print(f"✓ {label_1} ({conf_1:.2f}%)")
    
    print("🤖 Model 3 (DFD-v2)...", end=" ", flush=True)
    result_3 = predict_model_3(image_path)
    label_3, conf_3 = parse_result(result_3)
    print(f"✓ {label_3} ({conf_3:.2f}%)")
    
    print("🔐 Sightengine API...", end=" ", flush=True)
    api_label, api_score = call_sightengine_api(image_path)
    if api_label:
        print(f"✓ {api_label} ({api_score:.4f})")
    else:
        print("❌ FAILED")
    
    # Verify
    print(f"\n{'─'*80}")
    final_label, final_conf, selected_model, status = verify_prediction_with_api(
        label_1, conf_1, label_3, conf_3, api_label, api_score
    )
    
    print(f"Final Result: {final_label} ({final_conf:.2f}%)")
    print(f"Selected Model: {selected_model}")
    print(f"Verification Status: {status}")
    
    # Check correctness
    correct = (final_label.lower() == true_label.lower())
    print(f"Correct: {'✅ YES' if correct else '❌ NO'}")
    
    return correct


# Test with a few images
if __name__ == "__main__":
    game_folder = os.path.join(os.path.dirname(__file__), 'game')
    real_folder = os.path.join(game_folder, 'real')
    fake_folder = os.path.join(game_folder, 'fake')
    
    print("\n" + "="*80)
    print("🧪 TESTING SIGHTENGINE API VERIFICATION SYSTEM")
    print("="*80)
    
    test_images = []
    
    # Get 2 real and 2 fake images
    if os.path.exists(real_folder):
        real_images = os.listdir(real_folder)[:2]
        test_images.extend([(os.path.join(real_folder, f), 'real') for f in real_images])
    
    if os.path.exists(fake_folder):
        fake_images = os.listdir(fake_folder)[:2]
        test_images.extend([(os.path.join(fake_folder, f), 'fake') for f in fake_images])
    
    correct_count = 0
    for image_path, true_label in test_images:
        result = test_image(image_path, true_label)
        if result:
            correct_count += 1
        time.sleep(1)  # Rate limiting for API
    
    print(f"\n{'='*80}")
    print(f"Test Results: {correct_count}/{len(test_images)} correct")
    print(f"Accuracy: {100*correct_count/len(test_images):.1f}%")
    print(f"{'='*80}\n")
