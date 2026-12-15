import unittest
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from image_loader import load_image, get_image_info
from image_processor import (
    resize_image,
    normalize_image,
    convert_to_grayscale,
    apply_gaussian_blur
)
from image_analysis import detect_edges, analyze_image
from classifier import ImageClassifier


class TestImageRecognition(unittest.TestCase):

    def setUp(self):
        self.image = Image.new(
            "RGB", (100, 80), color=(100, 150, 200)
        )

    def test_image_loading(self):
        buffer = BytesIO()
        self.image.save(buffer, format="PNG")
        buffer.seek(0)

        result = load_image(buffer)

        self.assertEqual(result.size, (100, 80))
        self.assertEqual(result.mode, "RGB")

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            load_image(BytesIO(b"Invalid image"))

    def test_image_information(self):
        info = get_image_info(self.image)

        self.assertEqual(info["width"], 100)
        self.assertEqual(info["height"], 80)
        self.assertEqual(info["total_pixels"], 8000)

    def test_image_resize(self):
        result = resize_image(self.image)

        self.assertEqual(result.shape, (224, 224, 3))

    def test_normalization(self):
        result = normalize_image(self.image)

        self.assertGreaterEqual(result.min(), 0)
        self.assertLessEqual(result.max(), 1)

    def test_grayscale_conversion(self):
        result = convert_to_grayscale(self.image)

        self.assertEqual(result.shape, (80, 100))

    def test_gaussian_blur(self):
        result = apply_gaussian_blur(self.image)

        self.assertEqual(result.shape, (80, 100, 3))

        with self.assertRaises(ValueError):
            apply_gaussian_blur(self.image, 4)

    def test_edge_detection(self):
        result = detect_edges(self.image)

        self.assertEqual(result.shape, (80, 100))
        self.assertEqual(np.count_nonzero(result), 0)

    def test_image_statistics(self):
        result = analyze_image(self.image)

        self.assertIn("brightness", result)
        self.assertIn("contrast", result)
        self.assertEqual(result["edge_density"], 0)

    def test_classification(self):
        model = Mock()

        model.infer.return_value = torch.tensor(
            [0.1, 0.8, 0.1]
        )

        model.get_categories.return_value = [
            "Cat", "Dog", "Bird"
        ]

        classifier = ImageClassifier(model)
        result = classifier.predict(self.image, top_k=1)

        self.assertEqual(result[0]["label"], "Dog")
        self.assertAlmostEqual(
            result[0]["confidence"], 0.8, places=5
        )


if __name__ == "__main__":
    unittest.main()
