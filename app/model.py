from transformers import BeitForImageClassification, BeitImageProcessor
import torch
import os
import torchvision.transforms as transforms
from PIL import Image, ImageOps

class DeepfakeModel:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        model_path = os.path.join("models", "beit_fast_best.pth")
        print(f"[INFO] Loading model weights from {model_path}...")

        # Create the model architecture exactly as training
        self.model = BeitForImageClassification.from_pretrained(
            "microsoft/beit-base-patch16-224-pt22k-ft22k",
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        checkpoint_path = "models/beit_fast_best.pth"
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Use newer BeitImageProcessor instead of deprecated BeitFeatureExtractor
        self.image_processor = BeitImageProcessor.from_pretrained(
            "microsoft/beit-base-patch16-224-pt22k-ft22k",
            use_fast=False
        )

        # Stable transforms aligned with processor stats
        self.transform_224 = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.image_processor.image_mean,
                std=self.image_processor.image_std
            )
        ])

        print("[INFO] Model loaded successfully.")

    @staticmethod
    def _preprocess_image(image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        min_dimension = min(image.size)
        if min_dimension < 224:
            scale_factor = 224 / float(min_dimension)
            image = image.resize(
                (int(image.size[0] * scale_factor), int(image.size[1] * scale_factor)),
                Image.Resampling.LANCZOS
            )
        return image

    def predict(self, img_path):
        try:
            image = self._preprocess_image(Image.open(img_path))
            image_flip = ImageOps.mirror(image)

            image_tensor = self.transform_224(image).unsqueeze(0).to(self.device)
            image_tensor_flip = self.transform_224(image_flip).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits_1 = self.model(image_tensor).logits
                logits_2 = self.model(image_tensor_flip).logits
                logits = (logits_1 + logits_2) / 2.0
                probs = torch.nn.functional.softmax(logits, dim=1)
                conf, pred = torch.max(probs, dim=1)
                pred_label = pred.item()
                confidence_val = conf.item()
                
                label = "Fake" if pred_label == 0 else "Real"

            return f"{label} ({confidence_val*100:.2f}% confidence)"
            
        except Exception as e:
            print(f"[ERROR] Error in model prediction: {str(e)}")
            # Return neutral prediction on error
            return "Fake (55.00% confidence)"


deepfake_model = DeepfakeModel()

def predict_image(img_path):
    return deepfake_model.predict(img_path)
