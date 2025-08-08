import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)

def apply_sharpen(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Applies a sharpening filter to the image."""
    # Standard sharpening kernel
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    # Adjust center weight based on strength
    kernel[1, 1] = 1 + strength * 4
    kernel = kernel / np.sum(kernel)  # Normalize the kernel
    return cv2.filter2D(img, -1, kernel)  # Apply convolution


def adjust_contrast(img: np.ndarray, alpha: float = 1.5, beta: int = 0) -> np.ndarray:
    """
    Adjusts contrast and brightness of an image.

    Args:
        img: Input image.
        alpha: Contrast control (1 does not change the image).
        beta: Brightness control.

    Returns:
        The contrast-adjusted image.
    """
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjusts the saturation of an image.

    Args:
        img: Input image.
        factor: Saturation factor (1 does not change the image).

    Returns:
       The saturation-adjusted image.
    """
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  # Convert to HSV
    h, s, v = cv2.split(hsv_img)  # Split into HSV channels
    s = np.clip(s * factor, 0, 255).astype(
        np.uint8
    )  # Scale saturation and clip, convert type
    hsv_img = cv2.merge([h, s, v])  # Merge channels back
    return cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)  # Convert back to BGR


def apply_unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """
    Applies unsharp masking for sharpening.

    Args:
        img: Input image.
        sigma: Standard deviation for Gaussian blur.
        strength: Sharpening strength.

    Returns:
        The sharpened image.
    """
    # Gaussian blur with kernel size derived from sigma
    blurred = cv2.GaussianBlur(
        img, (0, 0), sigma
    )  # Kernel size is automatically calculated
    # Add weighted difference between original and blurred image
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)  # Clip and convert type


def apply_posterize(img: np.ndarray, levels: int) -> np.ndarray:
    """
    Reduces the number of levels of intensity in an image (posterization).

    Args:
        img: Input image.
        levels: Number of intensity levels (2-8).

    Returns:
        The posterized image.
    """
    levels = max(2, min(levels, 8))  # Ensure levels are within a reasonable range
    scale = 255.0 / (levels - 1)  # Calculate scaling factor
    # Quantize pixel values using the calculated scale
    posterized = (img.astype(np.float32) / scale).astype(np.uint8) * scale
    return posterized.astype(np.uint8)


def apply_vibrance(img: np.ndarray, strength: float) -> np.ndarray:
    """
    Adjusts the vibrance of an image using a non-linear Look Up Table (LUT).
    Idea from:
    https://stackoverflow.com/questions/50474302/how-do-i-adjust-brightness-contrast-and-vibrance-with-opencv-python

    Args:
        img (np.ndarray): The input image in BGR format.
        strength (float): The strength of the vibrance adjustment.

    Returns:
        np.ndarray: The image with vibrance adjusted.
    """
    # Convert to HSV as float for better precision
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    # Create a non-linear LUT using a tanh function
    xval = np.arange(0, 256)
    if strength >= 0:
        # Boost mid-tones more than already saturated colors
        lut = np.clip(xval + (255 - xval) * (xval / 255.0) * strength, 0, 255).astype(np.uint8)
    else:
        # Negative strength reduces vibrance
        lut = np.clip(xval * (1.0 + strength), 0, 255).astype(np.uint8)

    # Apply the LUT to the saturation channel
    s = cv2.LUT(s.astype(np.uint8), lut)  # Ensure s is uint8 for LUT

    # Merge back to HSV, and convert to BGR
    hsv_modified = cv2.merge([h.astype(np.uint8), s, v.astype(np.uint8)])
    return cv2.cvtColor(hsv_modified, cv2.COLOR_HSV2BGR)