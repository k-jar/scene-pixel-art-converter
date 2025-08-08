from typing import List, Optional, Tuple
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    """Loads an image from the given path, handling grayscale option and errors."""
    flags = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {path}")
    return img


def load_custom_palette(palette_file: Optional[str]) -> Optional[np.ndarray]:
    """Loads a custom color palette from an image file."""
    if not palette_file:
        return None
    palette_img = cv2.imread(palette_file)
    if palette_img is None:
        raise ValueError(f"Failed to load palette image from {palette_file}")

    if palette_img.shape[0] == 1:
        palette = palette_img[0, :, :3]  # Row vector
    else:
        raise ValueError(
            "Palette image must have a single row of colors."
        )
    return palette


def generate_saliency_map(img: np.ndarray) -> np.ndarray:
    """Generates a saliency map for the input image using opencv's saliency module."""
    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    success, saliency_map = saliency.computeSaliency(img)
    if success:
        return (saliency_map * 255).astype(np.uint8)
    raise ValueError("Failed to generate saliency map.")


def auto_canny_thresholds(
    gray_image: np.ndarray, sigma: float = 0.33, method: str = "median"
):
    """Automatically determines Canny thresholds using median or Otsu method."""
    if method == "median":
        # Median-based thresholding
        median_val = np.median(gray_image)
        lower_threshold = int(max(0, (1.0 - sigma) * median_val))
        upper_threshold = int(min(255, (1.0 + sigma) * median_val))
    elif method == "otsu":
        # Otsu's method (finds optimal threshold based on intensity distribution)
        threshold_value, _ = cv2.threshold(
            gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        upper_threshold = int(threshold_value)
        lower_threshold = int(0.5 * upper_threshold)  # Common heuristic
    else:
        raise ValueError("Invalid method. Choose 'median' or 'otsu'.")
    return lower_threshold, upper_threshold


def auto_normal_threshold(normal_map: np.ndarray) -> float:
    """Automatically determines a normal map edge threshold."""
    # Normalize normal vectors
    normals = normal_map.astype(np.float32) / 127.5 - 1.0
    # TODO: Check compositor is consistent between scenes
    normals = normals[..., [2, 1, 0]]  # Blender to OpenCV coordinate system
    norms = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms != 0)

    neighbors_shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right
    max_angle_diff = np.zeros(normal_map.shape[:2], dtype=np.float32)

    # Calculate angular difference with neighboring pixels
    for dr, dc in neighbors_shifts:
        rolled_normals = np.roll(normals, shift=(dr, dc), axis=(0, 1))
        dot_product = np.sum(normals * rolled_normals, axis=2)
        dot_product = np.clip(dot_product, -1.0, 1.0)  # Ensure valid range for arccos
        angle = np.arccos(dot_product)
        max_angle_diff = np.maximum(max_angle_diff, angle)  # Keep maximum difference

    # Threshold: mean + 1.5 * standard deviation
    mean_angle = np.mean(max_angle_diff)
    std_angle = np.std(max_angle_diff)
    threshold_radians = mean_angle + 1.5 * std_angle
    return float(np.degrees(threshold_radians))


def detect_edges_from_greyscale_image(
    image: Optional[np.ndarray] = None,
    threshold1: int = 100,
    threshold2: int = 200,
) -> Optional[np.ndarray]:
    """Detects edges in a grayscale image using Canny edge detection."""
    if image is None:
        return None
    edges = cv2.Canny(image, threshold1, threshold2)
    return edges > 0  # Return boolean mask


def detect_edges_from_normal_map(
    normal_map: np.ndarray, threshold_degrees: float = 10.0
) -> Optional[np.ndarray]:
    """Detects edges in a normal map based on angular difference between normals."""
    if normal_map is None:
        return None

    # Normalize normal vectors
    normals = normal_map.astype(np.float32) / 127.5 - 1.0
    normals = normals[..., [2, 1, 0]]  # Blender to OpenCV coordinate system
    norms = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms != 0)

    neighbors_shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right
    max_angle_diff = np.zeros(normal_map.shape[:2], dtype=np.float32)

    # Calculate angular difference with neighboring pixels
    for dr, dc in neighbors_shifts:
        rolled_normals = np.roll(normals, shift=(dr, dc), axis=(0, 1))
        dot_product = np.sum(normals * rolled_normals, axis=2)
        dot_product = np.clip(dot_product, -1.0, 1.0)  # Ensure valid range for arccos
        angle = np.arccos(dot_product)
        max_angle_diff = np.maximum(max_angle_diff, angle)

    threshold_radians = np.deg2rad(threshold_degrees)  # Convert input to radians
    edges = max_angle_diff > threshold_radians  # Compare against threshold

    # Morphological closing to connect broken edge segments
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return edges.astype(bool)


def detect_edges_from_object_map(object_map: np.ndarray) -> np.ndarray:
    """Detects edges from an object map by identifying object boundaries."""
    if object_map is None:
        raise ValueError(f"Failed to load object map from {object_map}")

    # Assign a unique integer ID to each unique color in the object map
    unique_colors, label_image = np.unique(
        object_map.reshape(-1, 3), axis=0, return_inverse=True
    )
    label_image = label_image.reshape(object_map.shape[:2])

    # Calculate differences along x and y axes to find boundaries
    diff_x = np.diff(label_image, axis=1)
    diff_x = np.pad(diff_x, ((0, 0), (0, 1)), mode="constant")  # Pad to match original size

    diff_y = np.diff(label_image, axis=0)
    diff_y = np.pad(diff_y, ((0, 1), (0, 0)), mode="constant")

    # Edges are where differences are non-zero
    edge_mask = (diff_x != 0) | (diff_y != 0)
    edge_mask = edge_mask.astype(np.uint8) * 255

    # Apply morphological closing to fill gaps in the edges
    kernel = np.ones((3, 3), np.uint8)
    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, kernel)
    return edge_mask > 0


def detect_edges_from_image(
    img: np.ndarray, threshold1: int = 100, threshold2: int = 200
) -> np.ndarray:
    """Detects edges from an image using Canny and morphological operations."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)  # Reduce noise with Gaussian blur
    edges = cv2.Canny(blurred, threshold1, threshold2)  # Canny edge detection
    kernel = np.ones((3, 3), np.uint8)  # Closing kernel
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)  # Close gaps in edges

    return edges > 0


def stylized_specular(
    specular_input,
    min_area=10,
    max_area=100,
    shape="circle",
    falloff=0.8,
    size_multiplier=1.0,
    expansion_factor=1,
    threshold=127,
    tint_color=(255, 255, 255),
    tint_strength=0.0,
    intensity_multiplier=1.0,
    alpha=1.0,
    color_source=None,
):
    """Generates a stylized specular highlight mask with various shapes and falloff."""
    if specular_input is None:
        return None

    tint_color_bgr = tuple(reversed(tint_color))  # Convert RGB to BGR for opencv

    highlight_mask = np.zeros(
        specular_input.shape[:2] + (4,), dtype=np.uint8
    )

    # Threshold and blur the specular input
    specular_thresholded = cv2.threshold(
        specular_input, threshold, 255, cv2.THRESH_BINARY
    )[1]
    specular_blurred = cv2.GaussianBlur(specular_thresholded, (5, 5), 0)
    if len(specular_blurred.shape) == 3:  # Handle color input
        specular_blurred = cv2.cvtColor(specular_blurred, cv2.COLOR_BGR2GRAY)
        
    cv2.imwrite("specular_thresholdedblurred.png", specular_blurred)

    # Find contours of highlight regions
    contours, _ = cv2.findContours(
        specular_blurred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:  # Filter highlights by area
            x, y, w, h = cv2.boundingRect(contour)
            center = (x + w // 2, y + h // 2)

            # Sample color from the color source if provided, otherwise from specular input
            if color_source is not None and x < color_source.shape[1] and y < color_source.shape[0]:
                # Sample color from the corresponding position in color_source
                sampled_color = color_source[y, x]
            else:
                # Original behavior - sample from specular input
                sample_region = specular_input[y : y + h, x : x + w]
                sampled_color = (
                    np.max(sample_region, axis=(0, 1)).astype(np.uint8)
                    if sample_region.size > 0
                    else np.array([255, 255, 255], dtype=np.uint8)
                )

            # Blend sampled color with tint color
            blended_color = tint_strength * np.array(tint_color_bgr).astype(
                np.float32
            ) + (1.0 - tint_strength) * sampled_color.astype(np.float32)
            blended_color = np.clip(blended_color, 0, 255).astype(np.uint8)

            temp_mask = np.zeros(
                highlight_mask.shape, dtype=np.uint8
            ) 

            # Calculate size parameters based on shape
            radius = int(max(w, h) // 2 * size_multiplier)
            size = int(max(w, h) * size_multiplier)
            half_size = size // 2
            diamond_size = int(max(w, h) * 0.8 * size_multiplier) // 2
            plus_size = int(max(w, h) // 2 * size_multiplier)

            # Shape drawing parameters
            shape_params = {
                "circle": {"draw_func": cv2.circle, "params": (center, radius)},
                "square": {
                    "draw_func": cv2.rectangle,
                    "params": (
                        (center[0] - half_size, center[1] - half_size),
                        (center[0] + half_size, center[1] + half_size),
                    ),
                },
                "diamond": {
                    "draw_func": fill_diamond_poly,
                    "params": (center, diamond_size, temp_mask),
                },
                "plus": {
                    "draw_func": draw_plus_shape,
                    "params": (center, plus_size, temp_mask, blended_color),
                },
            }

            if shape in shape_params:
                draw_info = shape_params[shape]
                # Iterate to create falloff effect
                for i in range(
                    (
                        radius
                        if shape == "circle"
                        else (
                            half_size
                            if shape == "square"
                            else diamond_size if shape == "diamond" else plus_size
                        )
                    ),
                    -1,
                    -1,
                ):
                    # Calculate intensity with falloff
                    intensity = (
                        1.0
                        - (
                            float(i)
                            / (
                                radius
                                if shape == "circle"
                                else (
                                    half_size
                                    if shape == "square"
                                    else (
                                        diamond_size
                                        if shape == "diamond"
                                        else plus_size
                                    )
                                )
                            )
                        )
                        * falloff
                    )
                    intensity = np.clip(intensity * intensity_multiplier, 0, 1)
                    alpha_value = int(intensity * 255 * alpha)
                    alpha_value = np.clip(
                        alpha_value, 0, 255
                    )  # Ensure alpha is within [0, 255]
                    # Create BGRA color tuple
                    color_tuple = tuple(int(c) for c in blended_color) + (
                        int(alpha_value),
                    )

                    # Adjust drawing parameters based on current iteration (falloff)
                    current_params = list(draw_info["params"])
                    if shape == "circle":
                        current_params[1] = i  # Adjust radius
                    elif shape == "square":
                        current_params = [
                            (center[0] - i, center[1] - i),
                            (center[0] + i, center[1] + i),
                        ]  # Adjust rectangle points
                    elif shape == "diamond":
                        current_params = (
                            center,
                            i,
                            temp_mask,
                            color_tuple,
                        )  # Adjust size
                    elif shape == "plus":
                        current_params = (
                            center,
                            i,
                            temp_mask,
                            color_tuple,
                        )  # Adjust size

                    # Draw the shape with appropriate parameters
                    if shape in ["circle", "square"]:
                        draw_info["draw_func"](
                            temp_mask, *current_params, color_tuple, -1
                        )  # Filled shape
                    elif shape == "diamond":
                        fill_diamond_poly(*current_params)
                    elif shape == "plus":
                        draw_plus_shape(*current_params)

            # Dilate for highlight expansion and composite onto the main mask
            temp_mask = dilate_specular_highlights(temp_mask, expansion_factor)
            highlight_mask = alpha_composite(highlight_mask, temp_mask)
    return highlight_mask


def fill_diamond_poly(center, size, mask, color_tuple):
    """Fills a diamond shape polygon on the mask."""
    rect_points = np.array(
        [
            [center[0] - size, center[1]],  # Left
            [center[0], center[1] - size],  # Top
            [center[0] + size, center[1]],  # Right
            [center[0], center[1] + size],  # Bottom
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(mask, rect_points, color_tuple)


def draw_plus_shape(center, size, mask, color_tuple):
    """Draws a plus shape on the mask."""
    # Horizontal line
    cv2.line(
        mask,
        (center[0] - size, center[1]),
        (center[0] + size, center[1]),
        color_tuple,
        thickness=3,
    )
    # Vertical line
    cv2.line(
        mask,
        (center[0], center[1] - size),
        (center[0], center[1] + size),
        color_tuple,
        thickness=3,
    )


def dilate_specular_highlights(image: np.ndarray, expansion_factor: int) -> np.ndarray:
    """Dilates all channels of the image for highlight expansion."""
    if expansion_factor <= 0:
        return image
    kernel_size = 2 * expansion_factor + 1  # Kernel size based on expansion
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(image, kernel, iterations=1)


def alpha_composite(bg: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Alpha composites foreground over background, handling BGRA and BGR backgrounds."""
    bg = bg.astype(np.float32)
    fg = fg.astype(np.float32)

    # Add alpha channel to background if it's missing
    if bg.shape[2] == 3:
        bg = np.dstack([bg, 255 * np.ones(bg.shape[:2], dtype=np.float32)])

    # Calculate alpha values
    alpha_fg = fg[:, :, 3] / 255.0
    alpha_bg = bg[:, :, 3] / 255.0
    alpha_out = alpha_fg + alpha_bg * (1 - alpha_fg)

    # Composite each channel
    out_img = np.zeros_like(bg)
    for c in range(3):
        out_img[:, :, c] = (
            fg[:, :, c] * alpha_fg + bg[:, :, c] * alpha_bg * (1 - alpha_fg)
        ) / (alpha_out + 1e-8)  # Avoid division by zero

    out_img[:, :, 3] = alpha_out * 255  # Set output alpha
    return out_img.astype(np.uint8)


def desaturate_diffuse(diffuse_input, specular_input, factor=0.9):
    """Desaturates diffuse input based on specular intensity."""
    if diffuse_input is None or specular_input is None:
        return diffuse_input

    # Convert diffuse to HSV
    diffuse_hsv = cv2.cvtColor(diffuse_input, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(diffuse_hsv)

    # Convert specular to grayscale and normalize
    specular_gray = cv2.cvtColor(specular_input, cv2.COLOR_BGR2GRAY)
    specular_normalized = specular_gray.astype(np.float32) / 255.0

    # Desaturate based on specular intensity
    s_float = s.astype(np.float32) * (1.0 - specular_normalized * factor)
    s = np.clip(s_float, 0, 255).astype(np.uint8)  # Ensure valid saturation

    # Convert back to BGR
    diffuse_hsv_modified = cv2.merge([h, s, v])
    return cv2.cvtColor(diffuse_hsv_modified, cv2.COLOR_HSV2BGR)


def get_closest_object_color_id(
    object_map: np.ndarray,
    depth_map: np.ndarray,
    y: int,
    x: int,
    neighbors: List[Tuple[int, int]],
    depth_tolerance: float = 5.0,
) -> Optional[Tuple]:
    """
    Finds the color ID of the closest object at pixel (y, x) in the object map.

    Uses depth information to determine the closest object within a tolerance.
    """
    min_depth = float("-inf")
    closest_object_id = None

    for dy, dx in neighbors:
        ny, nx = y + dy, x + dx
        # Check boundaries
        if 0 <= ny < object_map.shape[0] and 0 <= nx < object_map.shape[1]:
            depth_val = depth_map[ny, nx]
            
            # Inverted depth: HIGHER values are closer
            if depth_val >= min_depth - depth_tolerance:
                if depth_val > min_depth + depth_tolerance:
                    # Found closer object
                    min_depth = depth_val
                    closest_object_id = tuple(object_map[ny, nx])
                else:
                    # Within tolerance, keep current object
                    closest_object_id = tuple(object_map[ny, nx])

    return closest_object_id


def get_object_average_color(
    img: np.ndarray, object_map: np.ndarray, object_color_id: Tuple
) -> Optional[np.ndarray]:
    """
    Gets the average color of an object in the image, given its color ID.
    """
    # Create a boolean mask for the object
    object_mask = np.all(object_map == object_color_id, axis=2)

    if np.any(object_mask):
        # Get the pixels belonging to the object and calculate the average color
        masked_pixels = img[object_mask]
        average_color = np.mean(masked_pixels, axis=0)
        return average_color.astype(np.float32)
    else:
        return None  # Object not found


def get_object_neighborhood_average_color(
    img: np.ndarray,
    object_map: np.ndarray,
    y: int,
    x: int,
    object_color_id: Tuple,
    max_search_radius: int = 10,
) -> Optional[np.ndarray]:
    """
    Gets the average color of an object's neighborhood near an outline pixel.

    Expands search until valid pixels are found or max radius is reached, using
    only the object map for object identification.
    """
    # Create boolean mask for object
    object_mask = np.all(object_map == object_color_id, axis=2)

    for radius in range(1, max_search_radius + 1):
        # Define neighborhood boundaries
        y_start = max(0, y - radius)
        y_end = min(img.shape[0], y + radius + 1)
        x_start = max(0, x - radius)
        x_end = min(img.shape[1], x + radius + 1)

        # Extract neighborhood regions
        neighborhood_object_mask = object_mask[y_start:y_end, x_start:x_end]
        neighborhood_img = img[y_start:y_end, x_start:x_end]

        #  Check and use the object mask.
        if np.any(neighborhood_object_mask):
            masked_pixels = neighborhood_img[neighborhood_object_mask]
            average_color = np.mean(masked_pixels, axis=0)
            return average_color.astype(np.float32)

    return None  # No valid pixels found within the maximum search radius


def alpha_blend(base_img, highlight_mask):
    """Alpha blends the highlight mask onto the base image."""
    if highlight_mask is None:
        return base_img

    base_img = base_img.astype(np.uint8)

    # Check if the highlight mask is BGRA
    if highlight_mask.shape[2] == 4:
        b, g, r, alpha = cv2.split(highlight_mask)
    else:
        logger.warning("Highlight mask is not BGRA. Returning original image.")
        return base_img  # Return original if not BGRA

    alpha = alpha.astype(np.float32) / 255.0  # Normalize alpha

    # Blend each channel
    blended_b = (b * alpha + base_img[:, :, 0] * (1 - alpha)).astype(np.uint8)
    blended_g = (g * alpha + base_img[:, :, 1] * (1 - alpha)).astype(np.uint8)
    blended_r = (r * alpha + base_img[:, :, 2] * (1 - alpha)).astype(np.uint8)

    return cv2.merge([blended_b, blended_g, blended_r])


def show_debug_mask(name: str, mask: Optional[np.ndarray]) -> None:
    """Shows a debug mask."""
    if mask is not None:
        mask_display = (mask * 255).astype(np.uint8) if mask.dtype != np.uint8 else mask
        cv2.imshow(name, mask_display)
        
def normalize_input_map(input_map: np.ndarray, quadratic: bool = False) -> np.ndarray:
    """
    Normalizes an input map (depth, saliency) to [0, 1] range with optional quadratic transformation.
    
    Args:
        input_map: The input map to normalize
        quadratic: Whether to apply quadratic normalization (useful for depth maps with quadratic falloff)
        
    Returns:
        The normalized input map
    """
    input_map = input_map.astype(np.float32)
    
    # Normalize to [0, 1]
    min_val = np.min(input_map)
    max_val = np.max(input_map)
    
    if max_val - min_val > 0:
        normalized_map = (input_map - min_val) / (max_val - min_val)
        
        # Apply quadratic transformation if requested
        if quadratic:
            normalized_map = normalized_map ** 2  # For quadratic falloff
            # Alternative: normalized_map = np.sqrt(normalized_map)  # For inverse quadratic effect
            
        return normalized_map
    else:
        return np.zeros_like(input_map)