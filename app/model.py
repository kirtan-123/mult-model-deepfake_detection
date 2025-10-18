from transformers import BeitForImageClassification, BeitFeatureExtractor
import torch, os
import torchvision.transforms as transforms
from PIL import Image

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

        # 1️⃣ Create the model architecture exactly as training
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

        # 3️⃣ Load processor
        self.feature_extractor = BeitFeatureExtractor.from_pretrained(
            "microsoft/beit-base-patch16-224-pt22k-ft22k"
        )

        # Define preprocessing exactly like training
        self.transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.feature_extractor.image_mean,
                std=self.feature_extractor.image_std
            )
        ])

        print("[INFO] Model loaded successfully.")

    def predict(self, img_path):
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            label = "Fake" if pred.item() == 0 else "Real"

        return f"{label} ({conf.item()*100:.2f}% confidence)"


deepfake_model = DeepfakeModel()

def predict_image(img_path):
    return deepfake_model.predict(img_path)
