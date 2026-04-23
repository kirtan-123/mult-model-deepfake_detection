"""
API Test Script - Evaluate all 40 game images using Sightengine Deepfake Detection API
"""

from pathlib import Path
import requests
import json
import time

# Sightengine API credentials (from api.py)
API_ENDPOINT = "https://api.sightengine.com/1.0/check.json"
API_USER = "192492570"
API_SECRET = "Q7p2YpApBoafb7L24PkDyRXC3DWGAuBt"

# Game folder paths
ROOT_DIR = Path(__file__).resolve().parent
GAME_DIR = ROOT_DIR / "game"
REAL_DIR = GAME_DIR / "real"
FAKE_DIR = GAME_DIR / "fake"


def collect_labeled_images():
    """Collect all labeled images from game folders."""
    if not REAL_DIR.exists() or not FAKE_DIR.exists():
        raise FileNotFoundError(f"Missing game folders. Expected: {REAL_DIR} and {FAKE_DIR}")

    real_images = sorted([p for p in REAL_DIR.iterdir() if p.is_file()])
    fake_images = sorted([p for p in FAKE_DIR.iterdir() if p.is_file()])

    dataset = []
    dataset.extend((path, "Real") for path in real_images)
    dataset.extend((path, "Fake") for path in fake_images)
    return dataset


def call_sightengine_api(image_path):
    """
    Call Sightengine API for deepfake detection.
    Returns: (deepfake_score, status)
    """
    try:
        params = {
            'models': 'deepfake',
            'api_user': API_USER,
            'api_secret': API_SECRET
        }

        with open(image_path, 'rb') as f:
            files = {'media': f}
            response = requests.post(API_ENDPOINT, files=files, data=params, timeout=10)

        data = response.json()

        if data.get('status') == 'success':
            deepfake_score = float(data.get('type', {}).get('deepfake', 0.0))
            return deepfake_score, 'success'
        else:
            error_msg = data.get('error', {}).get('message', 'Unknown error')
            return None, f"API Error: {error_msg}"

    except requests.exceptions.RequestException as e:
        return None, f"Request Error: {str(e)}"
    except json.JSONDecodeError:
        return None, "JSON Decode Error"
    except Exception as e:
        return None, f"Error: {str(e)}"


def classify_prediction(deepfake_score):
    """
    Classify image as Real or Fake based on deepfake score.
    Score: 0 = Real, 1 = Fake
    Threshold: 0.5 (0-0.5 = Real, 0.5+ = Fake)
    """
    if deepfake_score is None:
        return None
    return "Fake" if deepfake_score >= 0.5 else "Real"


def evaluate_api(dataset):
    """Evaluate API on all images and return metrics."""
    metrics = {
        "correct": 0,
        "total": len(dataset),
        "real_correct": 0,
        "real_total": 0,
        "fake_correct": 0,
        "fake_total": 0,
        "errors": 0,
        "predictions": []
    }

    print(f"\n{'='*80}")
    print(f"Sightengine Deepfake Detection API - Accuracy Evaluation")
    print(f"{'='*80}\n")

    for idx, (image_path, true_label) in enumerate(dataset, 1):
        deepfake_score, status = call_sightengine_api(image_path)

        if status != 'success':
            print(f"[{idx:2d}/{len(dataset)}] ❌ ERROR - {image_path.name}: {status}")
            metrics["errors"] += 1
            continue

        predicted_label = classify_prediction(deepfake_score)
        is_correct = predicted_label == true_label

        # Update counts
        metrics["correct"] += int(is_correct)
        if true_label == "Real":
            metrics["real_total"] += 1
            metrics["real_correct"] += int(is_correct)
        else:
            metrics["fake_total"] += 1
            metrics["fake_correct"] += int(is_correct)

        # Store prediction for analysis
        metrics["predictions"].append({
            "filename": image_path.name,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "deepfake_score": round(deepfake_score, 4),
            "is_correct": is_correct
        })

        # Print result
        status_icon = "✓" if is_correct else "✗"
        print(
            f"[{idx:2d}/{len(dataset)}] {status_icon} {image_path.name:20s} | "
            f"True: {true_label:4s} | Pred: {predicted_label:4s} | Score: {deepfake_score:.4f}"
        )

        # Rate limiting (API may have rate limits)
        if idx % 5 == 0:
            time.sleep(1)

    return metrics


def print_report(metrics):
    """Print detailed accuracy report."""
    total = metrics["total"]
    correct = metrics["correct"]
    errors = metrics["errors"]
    evaluated = total - errors

    print(f"\n{'='*80}")
    print(f"SIGHTENGINE API - ACCURACY REPORT")
    print(f"{'='*80}\n")

    if evaluated > 0:
        overall_accuracy = (correct / evaluated * 100.0)
        print(f"Overall Accuracy: {correct}/{evaluated} correct | {overall_accuracy:.2f}%")
        print(f"Errors: {errors}/{total}\n")

        if metrics["real_total"] > 0:
            real_accuracy = (metrics["real_correct"] / metrics["real_total"] * 100.0)
            print(f"Real Images: {metrics['real_correct']}/{metrics['real_total']} | {real_accuracy:.2f}%")

        if metrics["fake_total"] > 0:
            fake_accuracy = (metrics["fake_correct"] / metrics["fake_total"] * 100.0)
            print(f"Fake Images: {metrics['fake_correct']}/{metrics['fake_total']} | {fake_accuracy:.2f}%")
    else:
        print("No successful evaluations. Check API credentials and network connection.")

    print(f"\n{'='*80}\n")


def main():
    """Main execution."""
    try:
        dataset = collect_labeled_images()
        print(f"Found {len(dataset)} images: {len(list(REAL_DIR.iterdir()))} real, {len(list(FAKE_DIR.iterdir()))} fake")
        print("Testing Sightengine API on all game images...\n")

        metrics = evaluate_api(dataset)
        print_report(metrics)

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Fatal Error: {e}")


if __name__ == "__main__":
    main()
