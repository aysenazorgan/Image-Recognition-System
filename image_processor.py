import cv2
import numpy as np


def resize_image(image, width=224, height=224):
    """Resize an image to the specified dimensions."""

    array = np.asarray(image.convert("RGB"))

    return cv2.resize(
        array,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )


def normalize_image(image):
    """Normalize pixel values to the range [0, 1]."""

    return np.asarray(image, dtype=np.float32) / 255.0


def convert_to_grayscale(image):
    """Convert an RGB image to grayscale."""

    array = np.asarray(image.convert("RGB"))

    return cv2.cvtColor(
        array,
        cv2.COLOR_RGB2GRAY
    )


def apply_gaussian_blur(image, kernel_size=5):
    """Reduce image noise using Gaussian blur."""

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    array = np.asarray(image.convert("RGB"))

    return cv2.GaussianBlur(
        array,
        (kernel_size, kernel_size),
        0
    )


def preprocess_image(image):
    """Resize and normalize an RGB image."""

    resized = resize_image(image)

    return normalize_image(resized)
