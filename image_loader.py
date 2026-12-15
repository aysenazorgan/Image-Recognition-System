from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
MAX_PIXELS = 25_000_000


def load_image(file):
    """Load and validate an image file."""

    try:
        with Image.open(file) as image:

            if image.format not in SUPPORTED_FORMATS:
                raise ValueError("Unsupported image format.")

            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image is too large.")

            image = ImageOps.exif_transpose(image)

            return image.convert("RGB")

    except (UnidentifiedImageError, OSError,
            Image.DecompressionBombError) as error:
        raise ValueError("Invalid image file.") from error


def get_image_info(image):
    """Return basic image information."""

    return {
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "total_pixels": image.width * image.height
    }
