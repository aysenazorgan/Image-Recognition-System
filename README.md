# Image Recognition System

A Python application for image classification and classical computer vision. It combines a pretrained ResNet50 network with OpenCV image processing and a Streamlit dashboard.

## Features

- Upload and validate JPEG, PNG, BMP and WebP images (up to 25 million pixels).
- Rank the top 1–10 ImageNet categories using pretrained ResNet50.
- Visualize model scores, grayscale pixel histograms and RGB channel means with Plotly.
- Explore grayscale conversion, Gaussian blur, Canny edge detection and CLAHE contrast enhancement.
- Inspect image dimensions, brightness, pixel-intensity standard deviation and edge density.

## Getting started

Use Python 3.11 in a virtual environment. From the repository root:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell with `.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The CPU installation is sufficient for inference. For GPU acceleration, use a compatible PyTorch installation for your hardware. Open the local Streamlit address printed in the terminal, upload an image and click **Recognize Image**. The first recognition request needs internet access to download pretrained weights. Subsequent requests can reuse cached weights.

## Project structure

```text
Image-Recognition-System/
├── app.py                       # Streamlit dashboard
├── image_loader.py              # Image validation and metadata
├── image_processor.py           # Resizing and basic filters
├── recognition_model.py         # ResNet50 inference
├── classifier.py                # Top-k predictions
├── image_analysis.py            # Edges, contrast and statistics
├── visualizations.py            # Plotly charts
├── test_image_recognition.py    # Automated unit tests
├── requirements.txt
└── .github/workflows/tests.yml    # Continuous integration
```

## Testing

```bash
python -m unittest discover -v
```

The GitHub Actions workflow runs the unit tests on pushes and pull requests. The classification unit test uses a mock model and synthetic images; it does not download the pretrained weights or measure real-world prediction accuracy. The dashboard and real model inference should also be checked manually.

## Limitations

This is an educational prototype using pretrained ImageNet weights, not a model trained from scratch. It predicts image-level categories, not object locations or bounding boxes. Softmax scores are not calibrated guarantees of correctness. Images outside the training domain may be misclassified. Avoid uploading private images to public deployments.

## License

MIT (see `LICENSE`). Third-party libraries and pretrained weights are subject to their own terms.
