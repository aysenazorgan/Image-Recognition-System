import pandas as pd
import numpy as np
import plotly.express as px

from image_processor import convert_to_grayscale


def prediction_chart(predictions):
    """Visualize classification confidence scores."""

    data = pd.DataFrame(predictions)
    data = data.sort_values("percentage")

    figure = px.bar(
        data,
        x="percentage",
        y="label",
        orientation="h",
        color="percentage",
        color_continuous_scale="Blues",
        title="Image Classification Results",
        labels={
            "percentage": "Confidence (%)",
            "label": "Category"
        }
    )

    figure.update_xaxes(range=[0, 100])

    return figure


def pixel_histogram(image):
    """Visualize grayscale pixel distribution."""

    gray = convert_to_grayscale(image)

    return px.histogram(
        x=gray.flatten(),
        nbins=50,
        title="Pixel Intensity Distribution",
        labels={"x": "Pixel Intensity"}
    )


def color_distribution(image):
    """Calculate average RGB channel intensities."""

    array = np.asarray(image.convert("RGB"))

    data = pd.DataFrame({
        "channel": ["Red", "Green", "Blue"],
        "intensity": array.mean(axis=(0, 1))
    })

    return px.bar(
        data,
        x="channel",
        y="intensity",
        color="channel",
        color_discrete_map={
            "Red": "red",
            "Green": "green",
            "Blue": "blue"
        },
        title="Average RGB Channel Intensities",
        range_y=[0, 255]
    )
