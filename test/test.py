from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from app.model import predict_image as predict_model_1
from app.model_2 import predict_image as predict_model_2
from app.model_3 import predict_image as predict_model_3


ROOT_DIR = Path(__file__).resolve().parent
GAME_DIR = ROOT_DIR / "game"
REAL_DIR = GAME_DIR / "real"
FAKE_DIR = GAME_DIR / "fake"


def collect_labeled_images() -> List[Tuple[Path, str]]:
	if not REAL_DIR.exists() or not FAKE_DIR.exists():
		raise FileNotFoundError(f"Missing game folders. Expected: {REAL_DIR} and {FAKE_DIR}")

	real_images = sorted([p for p in REAL_DIR.iterdir() if p.is_file()])
	fake_images = sorted([p for p in FAKE_DIR.iterdir() if p.is_file()])

	dataset: List[Tuple[Path, str]] = []
	dataset.extend((path, "Real") for path in real_images)
	dataset.extend((path, "Fake") for path in fake_images)
	return dataset


def normalize_label(raw: str) -> str:
	text = str(raw).strip().lower()
	if "fake" in text:
		return "Fake"
	return "Real"


def parse_model_text_output(output_text: str) -> Tuple[str, float]:
	label = normalize_label(output_text)
	confidence = 0.0

	try:
		if "(" in output_text and "%" in output_text:
			confidence_text = output_text.split("(", 1)[1].split("%", 1)[0]
			confidence = float(confidence_text.strip())
	except Exception:
		confidence = 0.0

	return label, confidence


def evaluate_all_models(dataset: List[Tuple[Path, str]]) -> Dict[str, Dict[str, int]]:
	metrics = {
		"Model 1 (BeIT)": {"correct": 0, "total": 0},
		"Model 2 (SigLIP-SRM)": {"correct": 0, "total": 0},
		"Model 3 (DFD-v2)": {"correct": 0, "total": 0},
	}

	for image_path, true_label in dataset:
		# Model 1 expects image path and returns formatted string
		m1_output = predict_model_1(str(image_path))
		m1_label, _ = parse_model_text_output(m1_output)

		# Model 2 expects PIL image and returns (label, confidence)
		pil_image = Image.open(image_path).convert("RGB")
		m2_label_raw, _ = predict_model_2(pil_image)
		m2_label = normalize_label(m2_label_raw)

		# Model 3 accepts image path and returns formatted string
		m3_output = predict_model_3(str(image_path))
		m3_label, _ = parse_model_text_output(m3_output)

		metrics["Model 1 (BeIT)"]["total"] += 1
		metrics["Model 2 (SigLIP-SRM)"]["total"] += 1
		metrics["Model 3 (DFD-v2)"]["total"] += 1

		if m1_label == true_label:
			metrics["Model 1 (BeIT)"]["correct"] += 1
		if m2_label == true_label:
			metrics["Model 2 (SigLIP-SRM)"]["correct"] += 1
		if m3_label == true_label:
			metrics["Model 3 (DFD-v2)"]["correct"] += 1

	return metrics


def print_report(metrics: Dict[str, Dict[str, int]]):
	print("\n=== Deepfake Model Accuracy Report ===")
	for model_name, values in metrics.items():
		correct = values["correct"]
		total = values["total"]
		accuracy = (correct / total * 100.0) if total else 0.0
		print(f"{model_name}: {correct}/{total} correct | Accuracy = {accuracy:.2f}%")


def main():
	dataset = collect_labeled_images()
	print(f"Found {len(dataset)} images: {len(list(REAL_DIR.iterdir()))} real, {len(list(FAKE_DIR.iterdir()))} fake")
	print("Running inference for Model 1, Model 2, and Model 3...")
	metrics = evaluate_all_models(dataset)
	print_report(metrics)


if __name__ == "__main__":
	main()

