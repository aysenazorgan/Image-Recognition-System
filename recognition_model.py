import torch
from torchvision.models import resnet50, ResNet50_Weights


class RecognitionModel:
    """Pretrained deep learning model for image recognition."""

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.weights = ResNet50_Weights.DEFAULT

        self.model = resnet50(weights=self.weights)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = self.weights.transforms()
        self.categories = self.weights.meta["categories"]

    def prepare_image(self, image):
        """Prepare an image for model inference."""

        tensor = self.transform(image.convert("RGB"))

        return tensor.unsqueeze(0).to(self.device)

    def infer(self, image):
        """Generate classification probabilities."""

        tensor = self.prepare_image(image)

        with torch.inference_mode():
            output = self.model(tensor)
            probabilities = torch.softmax(output, dim=1)

        return probabilities.squeeze(0).cpu()

    def get_categories(self):
        """Return supported ImageNet categories."""

        return self.categories
