import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image, ImageOps


MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakeModelV3:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        print(f"[INFO] Loading Model 3 from {MODEL_ID}...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        self.model.to(DEVICE)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

        self.id2label = getattr(self.model.config, "id2label", {}) or {}
        print("[INFO] Model 3 loaded successfully.")

    @staticmethod
    def _normalize_label(raw_label):
        text = str(raw_label).strip().lower()
        # Calibrated mapping for this checkpoint:
        # label names are {0: Realism, 1: Deepfake} but effective polarity is inverted
        # on our validation set, so we map them accordingly.
        if "realism" in text:
            return "Fake"
        if "deepfake" in text:
            return "Real"
        if "fake" in text:
            return "Fake"
        if "real" in text or "auth" in text:
            return "Real"
        return "Fake"

    @staticmethod
    def _preprocess_image(pil_image):
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        if min(pil_image.size) < 224:
            scale = 224 / float(min(pil_image.size))
            pil_image = pil_image.resize(
                (int(pil_image.size[0] * scale), int(pil_image.size[1] * scale)),
                Image.Resampling.LANCZOS
            )
        return pil_image

    def predict(self, image_input):
        if isinstance(image_input, str):
            pil_image = Image.open(image_input)
        else:
            pil_image = image_input

        pil_image = self._preprocess_image(pil_image)
        pil_image_flip = ImageOps.mirror(pil_image)

        inputs_1 = self.processor(images=pil_image, return_tensors="pt")
        inputs_1 = {k: v.to(DEVICE) for k, v in inputs_1.items()}

        inputs_2 = self.processor(images=pil_image_flip, return_tensors="pt")
        inputs_2 = {k: v.to(DEVICE) for k, v in inputs_2.items()}

        with torch.no_grad():
            outputs_1 = self.model(**inputs_1)
            outputs_2 = self.model(**inputs_2)
            logits = (outputs_1.logits + outputs_2.logits) / 2.0
            probs = F.softmax(logits, dim=-1)[0]
            pred_idx = int(torch.argmax(probs).item())
            confidence = float(probs[pred_idx].item())

        raw_label = self.id2label.get(pred_idx, str(pred_idx))
        label = self._normalize_label(raw_label)

        return label, confidence


deepfake_model_v3 = DeepfakeModelV3()


def predict_image(image_input):
    label, confidence = deepfake_model_v3.predict(image_input)
    return f"{label} ({confidence * 100:.2f}% confidence)"


def predict_image_raw(image_input):
    return deepfake_model_v3.predict(image_input)
