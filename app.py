import streamlit as st

from image_loader import load_image, get_image_info
from image_processor import (
    convert_to_grayscale,
    apply_gaussian_blur
)
from image_analysis import (
    detect_edges,
    enhance_contrast,
    analyze_image
)
from recognition_model import RecognitionModel
from classifier import ImageClassifier
from visualizations import (
    prediction_chart,
    pixel_histogram,
    color_distribution
)


st.set_page_config(
    page_title="Image Recognition System",
    page_icon="📷",
    layout="wide"
)

st.title("Image Recognition System")
st.write(
    "Deep learning image classification "
    "and computer vision analysis."
)


@st.cache_resource
def load_classifier():
    return ImageClassifier(RecognitionModel())


st.sidebar.header("Analysis Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

top_k = st.sidebar.slider(
    "Number of predictions",
    min_value=1,
    max_value=10,
    value=5
)

if uploaded_file is not None:

    try:
        image = load_image(uploaded_file)
        info = get_image_info(image)

        left, right = st.columns(2)

        with left:
            st.subheader("Original Image")
            st.image(image)

        with right:
            st.subheader("Image Information")

            st.metric("Width", info["width"])
            st.metric("Height", info["height"])
            st.metric("Total Pixels", info["total_pixels"])

        classification, processing, statistics = st.tabs([
            "Image Classification",
            "Image Processing",
            "Image Statistics"
        ])

        with classification:

            if st.button("Recognize Image"):

                with st.spinner("Analyzing image..."):
                    classifier = load_classifier()
                    predictions = classifier.predict(image, top_k)

                best = predictions[0]

                st.subheader("Best Prediction")

                st.metric(
                    best["label"].title(),
                    f"{best['percentage']:.2f}%"
                )

                st.write(
                    "Confidence level:",
                    classifier.classify_confidence(
                        best["confidence"]
                    )
                )

                st.plotly_chart(
                    prediction_chart(predictions)
                )

                st.dataframe(predictions)

        with processing:

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    convert_to_grayscale(image),
                    caption="Grayscale"
                )

                st.image(
                    detect_edges(image),
                    caption="Canny Edge Detection"
                )

            with col2:
                st.image(
                    apply_gaussian_blur(image),
                    caption="Gaussian Blur"
                )

                st.image(
                    enhance_contrast(image),
                    caption="Enhanced Contrast"
                )

        with statistics:

            stats = analyze_image(image)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Brightness",
                f"{stats['brightness']:.2f}"
            )

            c2.metric(
                "Contrast",
                f"{stats['contrast']:.2f}"
            )

            c3.metric(
                "Edge Density",
                f"{stats['edge_density']:.2f}%"
            )

            st.plotly_chart(pixel_histogram(image))
            st.plotly_chart(color_distribution(image))

    except Exception as error:
        st.error(f"Unable to process image: {error}")

else:
    st.info("Upload an image to begin.")

st.divider()

st.caption(
    "Powered by PyTorch, ResNet50 and OpenCV. "
    "Predictions may be inaccurate and are limited "
    "to ImageNet categories."
)
