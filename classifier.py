import torch


class ImageClassifier:
    """Process and rank image classification results."""

    def __init__(self, recognition_model):
        self.model = recognition_model

    def predict(self, image, top_k=5):
        """Return the most likely image categories."""

        probabilities = self.model.infer(image)
        categories = self.model.get_categories()

        if not 1 <= top_k <= len(categories):
            raise ValueError("Invalid number of predictions.")

        scores, indices = torch.topk(
            probabilities, top_k
        )

        results = []

        for score, index in zip(scores, indices):
            results.append({
                "label": categories[index.item()],
                "confidence": float(score.item()),
                "percentage": float(score.item() * 100)
            })

        return results

    def get_best_prediction(self, image):
        """Return the highest-ranked prediction."""

        return self.predict(image, top_k=1)[0]

    def classify_confidence(self, confidence):
        """Describe the model confidence level."""

        if confidence >= 0.80:
            return "High"

        elif confidence >= 0.50:
            return "Medium"

        return "Low"
