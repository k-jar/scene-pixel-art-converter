import numpy as np
import cv2
import logging
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import VGG16_Weights
from skimage.metrics import structural_similarity


# Temporary solution for numpy deprecation
def patch_asscalar(a):
    return a.item()


setattr(np, "asscalar", patch_asscalar)

logger = logging.getLogger(__name__)


def calculate_measures(
    original_img: np.ndarray, processed_img: np.ndarray, small_img: np.ndarray
) -> dict:
    """Calculates various objective image quality measures."""
    # Ensure images have the same data type
    if original_img.dtype != processed_img.dtype:
        processed_img = processed_img.astype(original_img.dtype)

    measures = {}
    measures["mse"] = calculate_mse(original_img, processed_img)
    measures["delta_e"] = calculate_delta_e(original_img, processed_img)
    measures["psnr"] = cv2.PSNR(original_img, processed_img)  # Use OpenCV's PSNR
    measures["edge_similarity"] = calculate_edge_similarity(original_img, processed_img)
    measures["perceptual_loss"] = calculate_perceptual_loss(original_img, processed_img)

    # Calculate SSIM on grayscale images
    original_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    processed_gray = cv2.cvtColor(processed_img, cv2.COLOR_BGR2GRAY)
    measures["structural_similarity"] = (
        structural_similarity(original_gray, processed_gray, data_range=255)
    )

    # Store resolution of the small image
    small_img_height, small_img_width = small_img.shape[:2]
    measures["small_img_resolution"] = f"{small_img_width}x{small_img_height}"

    # Calculate downscaling factor
    original_height, original_width = original_img.shape[:2]
    if small_img_height > 0 and small_img_width > 0:
        height_downscale = original_height / small_img_height
        width_downscale = original_width / small_img_width
        measures["downscaling_factor"] = (
            f"{width_downscale:.2f}x{height_downscale:.2f}"
        )
    else:
        measures["downscaling_factor"] = (
            "N/A"
        )

    # Calculate and add color metrics for the small image
    color_metrics_small = calculate_color_palette_metrics(small_img)
    measures.update({f"out_small_{k}": v for k, v in color_metrics_small.items()})

    return measures


class VGG16FeatureExtractor(nn.Module):
    """Feature extractor based on VGG16 for perceptual loss."""

    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Load pre-trained VGG16 model
        vgg16 = (
            models.vgg16(weights=VGG16_Weights.DEFAULT).features.eval().to(self.device)
        )
        # Define feature slices
        self.slices = nn.ModuleList(
            [
                nn.Sequential(*list(vgg16.children())[:4]),
                nn.Sequential(*list(vgg16.children())[4:9]),
                nn.Sequential(*list(vgg16.children())[9:16]),
            ]
        )
        # Freeze VGG16 parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        # Pass input through each slice and collect features
        for slice_layer in self.slices:
            x = slice_layer(x)
            features.append(x)
        return features


def calculate_perceptual_loss(
    original_img: np.ndarray, processed_img: np.ndarray
) -> float:
    """Calculates perceptual loss using VGG16 features."""
    # Convert images to RGB (because VGG16 expects RGB input)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    processed_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Image transformation pipeline
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # Convert to tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    # Apply transformations and move tensors to the device
    original_tensor = transform(original_img).unsqueeze(0).to(device)
    processed_tensor = transform(processed_img).unsqueeze(0).to(device)

    # Initialize feature extractor
    if not hasattr(calculate_perceptual_loss, "feature_extractor"):
        calculate_perceptual_loss.feature_extractor = VGG16FeatureExtractor().to(device)

    # Extract features without gradient calculation
    with torch.no_grad():
        original_features = calculate_perceptual_loss.feature_extractor(original_tensor)
        processed_features = calculate_perceptual_loss.feature_extractor(
            processed_tensor
        )

    # Weights for each layer's loss
    weights = [1.0, 0.75, 0.5]
    total_loss = 0

    # Calculate weighted MSE loss for each layer
    for feat_orig, feat_proc, weight in zip(
        original_features, processed_features, weights
    ):
        # Normalize each set of features, adding a small value to avoid issues if the std is 0.
        feat_orig = feat_orig / (torch.std(feat_orig) + 1e-8)
        feat_proc = feat_proc / (torch.std(feat_proc) + 1e-8)
        layer_loss = nn.functional.mse_loss(feat_orig, feat_proc)  # MSE loss
        total_loss += weight * layer_loss.item()
    return total_loss / sum(weights)  # Return average weighted loss


def color_distribution(image):
    """Counts unique colors and their frequencies in an image."""
    pixels = image.reshape((-1, 3))  # Flatten image to a list of pixels
    unique_colors, counts = np.unique(pixels, axis=0, return_counts=True)
    return unique_colors, counts


def plot_color_distribution(unique_colors, counts):
    """Plots color distribution as a bar chart."""
    # Sort colors by hue for better visualization
    hue = np.arctan2(unique_colors[:, 1], unique_colors[:, 0])  # Calculate hue
    sorted_indices = np.argsort(hue)  # Sort by hue
    sorted_colors = unique_colors[sorted_indices]
    sorted_counts = counts[sorted_indices]

    # Create bar chart
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(sorted_colors)), sorted_counts, color=sorted_colors / 255.0)
    plt.xlabel("Color Index")
    plt.ylabel("Count")
    plt.title("Color Distribution in the Image")
    plt.show()


def calculate_mse(original_img, quantized_img):
    """Calculates Mean Squared Error between two images."""
    mse = np.mean((original_img - quantized_img) ** 2)  # MSE formula
    return mse


def calculate_delta_e(original_img: np.ndarray, quantized_img: np.ndarray) -> float:
    """Calculates Delta E color difference using CIE76 formula."""
    # Convert images to LAB color space
    original_lab = cv2.cvtColor(original_img, cv2.COLOR_BGR2LAB)
    quantized_lab = cv2.cvtColor(quantized_img, cv2.COLOR_BGR2LAB)

    # Calculate Euclidean distance in LAB space
    delta_e = np.sqrt(np.sum((original_lab - quantized_lab) ** 2, axis=2))
    normalized_delta_e = np.mean(delta_e) / 100.0  # Normalize by max DeltaE (100)
    return normalized_delta_e * 100


def calculate_edge_similarity(
    original_img: np.ndarray, processed_img: np.ndarray
) -> float:
    """Calculates edge similarity between two images using Canny edge detection."""
    # Detect edges using Canny
    original_edges = cv2.Canny(original_img, 100, 200)
    processed_edges = cv2.Canny(processed_img, 100, 200)

    # Calculate similarity (percentage of matching edge pixels)
    edge_similarity = np.mean(original_edges == processed_edges)
    return edge_similarity * 100


def calculate_color_palette_metrics(image: np.ndarray) -> dict:
    """Calculates color palette metrics."""
    unique_colors, counts = color_distribution(image)  # Get unique colors and counts
    num_colors = len(unique_colors)
    contrast = np.std(counts)  # Standard deviation of color counts

    # Colorfulness (using LAB color space)
    lab_colors = cv2.cvtColor(
        np.array([unique_colors], dtype=np.uint8), cv2.COLOR_BGR2LAB
    )[0]
    colorfulness = np.std(lab_colors)

    # Coverage (top N colors)
    sorted_indices = np.argsort(counts)[
        ::-1
    ]  # Get indices of colors, sorted by count (descending)
    top_n = min(5, num_colors)  # Limit to top 5 (or fewer)
    top_n_counts = counts[sorted_indices[:top_n]]
    coverage = (
        (np.sum(top_n_counts) / np.sum(counts)) * 100 if np.sum(counts) > 0 else 0
    )  # Percentage of pixels covered by top N colors

    # Dominant Colors (BGR format)
    dominant_colors = unique_colors[sorted_indices[:top_n]].tolist()

    # Average DeltaE (within the palette)
    if num_colors > 1:  # Need at least 2 colors for DeltaE
        delta_e_values = []
        for i in range(num_colors):
            # Calculate distances to all other colors
            distances = np.sqrt(np.sum((lab_colors - lab_colors[i]) ** 2, axis=1))
            distances[i] = np.inf  # Set distance to itself to infinity
            nearest_neighbor_index = np.argmin(distances)  # Find nearest neighbor
            delta_e = distances[nearest_neighbor_index]  # DeltaE with nearest neighbor
            delta_e_values.append(delta_e)
        average_delta_e = np.mean(delta_e_values)  # Average DeltaE
    else:
        average_delta_e = 0.0  # If only one color, DeltaE is 0

    # Return metrics as a dictionary
    return {
        "num_colors": num_colors,
        "contrast": contrast,
        "colorfulness": colorfulness,
        "coverage": coverage,
        "dominant_colors": dominant_colors,
        "average_delta_e": average_delta_e,
    }