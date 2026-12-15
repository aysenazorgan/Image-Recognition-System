import cv2
import numpy as np

from image_processor import convert_to_grayscale


def detect_edges(image, threshold1=100, threshold2=200):
    """Detect image edges using the Canny algorithm."""

    gray = convert_to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    return cv2.Canny(
        blurred,
        threshold1,
        threshold2
    )


def enhance_contrast(image):
    """Improve image contrast using CLAHE."""

    gray = convert_to_grayscale(image)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def calculate_edge_density(image):
    """Calculate the percentage of edge pixels."""

    edges = detect_edges(image)

    return float(
        np.count_nonzero(edges) / edges.size * 100
    )


def analyze_image(image):
    """Generate basic image analysis statistics."""

    gray = convert_to_grayscale(image)

    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "edge_density": calculate_edge_density(image)
    }
