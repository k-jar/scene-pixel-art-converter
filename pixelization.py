import logging
from typing import List, Tuple
import numpy as np
import cv2
from skimage.segmentation import slic
from config import SlicConfig, PixelizationMethod

logger = logging.getLogger(__name__)


class Pixelizer:
    """Base class for all pixelizers."""

    def pixelize(self, img: np.ndarray) -> np.ndarray:
        """Applies pixelization to the input image."""
        raise NotImplementedError("Subclasses must implement the pixelize method.")


class NoPixelizer(Pixelizer):
    """Returns the original image (no pixelization)."""

    def __init__(self):
        self.pixel_size = 1  # Represents no scaling

    def pixelize(self, img: np.ndarray) -> np.ndarray:
        return img


class SimplePixelizer(Pixelizer):
    """Pixelizer using downscaling and upscaling for a pixelated effect."""

    def __init__(self, pixel_size: int, antialias: bool = False):
        """Initializes SimplePixelizer with pixel size and anti-aliasing option."""
        self.pixel_size = pixel_size
        self.antialias = antialias

    def pixelize(self, img: np.ndarray) -> np.ndarray:
        """Applies simple pixelization to the input image."""
        height, width = img.shape[:2]
        # Calculate new dimensions, ensuring they are at least 1
        new_width = max(1, width // self.pixel_size)
        new_height = max(1, height // self.pixel_size)

        # Downscale
        small_img = cv2.resize(
            img, (new_width, new_height), interpolation=cv2.INTER_AREA
        )

        if self.antialias:
            # Apply a small Gaussian blur after downscaling, but before upscaling
            # This softens the edges slightly, reducing the harsh pixelated look
            small_img = cv2.GaussianBlur(small_img, (3, 3), 0)

        # Crucially, use INTER_NEAREST for upscaling to maintain the pixelated look.
        return small_img


class SLICPixelizer(Pixelizer):
    """Pixelizer using SLIC segmentation."""

    def __init__(self, slic_config: SlicConfig):
        """Initializes SLICPixelizer with SLIC configuration."""
        self.slic_config = slic_config

    def pixelize(self, img: np.ndarray) -> np.ndarray:
        """Applies SLIC-based pixelization, using median color."""
        n_segments = self.slic_config.segments

        logger.info(
            f"segments={n_segments}, compactness={self.slic_config.compactness}"
        )

        # Apply SLIC segmentation
        segments = slic(
            img,
            n_segments=n_segments,
            compactness=self.slic_config.compactness,
            start_label=0,
            enforce_connectivity=True,  # Prevent disconnected segments
        )

        # Calculate median color for each segment
        out_img = np.zeros_like(img)
        for i in range(segments.max() + 1):
            mask = segments == i
            if np.any(mask):  # Handle cases where a segment might be empty
                median_color = np.median(
                    img[mask], axis=0
                )  # Calculate median color of segment
                out_img[mask] = median_color

        return out_img


class AdaptiveGridPixelizer(Pixelizer):
    """Pixelizer that subdivides different regions of the image based on variance."""

    def __init__(self, min_cell_size: int, max_cell_size: int, max_depth: int = 3, variance_threshold: float = 20.0):
        """
        Initializes AdaptiveGridPixelizer.

        Args:
            min_cell_size: Minimum cell size.
            max_cell_size: Maximum cell size.
            max_depth: Maximum recursion depth for cell subdivision.
            variance_threshold: Cells with variance below this are not subdivided.
        """
        self.min_cell_size = min_cell_size
        self.max_cell_size = max_cell_size
        self.max_depth = max_depth
        self.variance_threshold = variance_threshold
        self.pixel_size = min_cell_size

    def _get_cell_variance(self, img_cell: np.ndarray) -> float:
        """Calculates the color variance within a cell."""
        if img_cell.size == 0:
            return 0
        return np.mean(np.std(img_cell, axis=(0, 1)))

    def _should_subdivide(self, img_cell: np.ndarray, width: int, height: int) -> bool:
        """Determines if a cell should be subdivided based on variance and size."""
        # Don't subdivide if cell is already at minimum size
        if width <= self.min_cell_size and height <= self.min_cell_size:
            return False
            
        # Check variance
        variance = self._get_cell_variance(img_cell)
        return variance >= self.variance_threshold

    def _adaptive_subdivide(self, img: np.ndarray, rect: tuple, depth: int) -> list:
        """
        Recursively subdivides the image based on variance.

        Args:
            img: The image (or sub-image).
            rect: A tuple (x, y, width, height) defining the current cell.
            depth: Current recursion depth.

        Returns:
            A list of tuples (rectangle, color) for each final cell.
        """
        x, y, w, h = rect
        cell = img[y:y+h, x:x+w]
        
        # Base cases: max depth reached or shouldn't subdivide
        if depth >= self.max_depth or not self._should_subdivide(cell, w, h):
            median_color = np.median(cell, axis=(0, 1)).astype(np.uint8)
            return [(rect, median_color)]

        # Calculate subdivision dimensions
        half_w = max(self.min_cell_size, w // 2)
        half_h = max(self.min_cell_size, h // 2)
        
        # Handle cases where we can't subdivide further
        if half_w == w and half_h == h:
            median_color = np.median(cell, axis=(0, 1)).astype(np.uint8)
            return [(rect, median_color)]

        # Determine which quadrants to create
        quadrants = []
        if half_w < w and half_h < h:
            # Can subdivide in both dimensions
            quadrants = [
                (x, y, half_w, half_h), # Top-left
                (x + half_w, y, w - half_w, half_h), # Top-right
                (x, y + half_h, half_w, h - half_h), # Bottom-left
                (x + half_w, y + half_h, w - half_w, h - half_h), # Bottom-right
            ]
        elif half_w < w:
            # Can only subdivide horizontally
            quadrants = [
                (x, y, half_w, h), # Left
                (x + half_w, y, w - half_w, h), # Right
            ]
        elif half_h < h:
            # Can only subdivide vertically
            quadrants = [
                (x, y, w, half_h), # Top
                (x, y + half_h, w, h - half_h), # Bottom
            ]

        # Process each quadrant
        results = []
        for q_rect in quadrants:
            results.extend(self._adaptive_subdivide(img, q_rect, depth + 1))
        return results

    def pixelize(self, img: np.ndarray) -> np.ndarray:
        """Applies adaptive grid pixelization."""
        logger.info(
            f"min_cell_size={self.min_cell_size}, max_cell_size={self.max_cell_size},"
            f"max_depth={self.max_depth}, variance_threshold={self.variance_threshold}"
        )

        original_height, original_width = img.shape[:2]

        # Calculate padding dimensions
        rows = (original_height + self.max_cell_size - 1) // self.max_cell_size
        cols = (original_width + self.max_cell_size - 1) // self.max_cell_size
        pad_height = rows * self.max_cell_size - original_height
        pad_width = cols * self.max_cell_size - original_width

        # Pad the image
        padded_img = cv2.copyMakeBorder(
            img, 0, pad_height, 0, pad_width, cv2.BORDER_REFLECT
        )
        padded_height, padded_width = padded_img.shape[:2]

        # Create initial cells at max_cell_size
        initial_cells = [
            (x, y, min(self.max_cell_size, padded_width - x), min(self.max_cell_size, padded_height - y))
            for y in range(0, padded_height, self.max_cell_size)
            for x in range(0, padded_width, self.max_cell_size)
        ]

        # Process cells recursively
        result_cells = []
        for cell in initial_cells:
            result_cells.extend(self._adaptive_subdivide(padded_img, cell, 0))

        # Create output image with median colors
        out_img_full = np.zeros_like(padded_img)
        for (x, y, w, h), color in result_cells:
            out_img_full[y:y+h, x:x+w] = color

        # Remove padding to get the pixelated image at original resolution
        processed_full_img = out_img_full[:original_height, :original_width]

        # Downscale the result before returning
        if self.min_cell_size > 1: # Only downscale if min_cell_size indicates reduction
             target_height = max(1, original_height // self.min_cell_size)
             target_width = max(1, original_width // self.min_cell_size)
             logger.info(f"Downscaling AdaptiveGrid output to {target_width}x{target_height}")
             out_small_img = cv2.resize(
                 processed_full_img,
                 (target_width, target_height),
                 interpolation=cv2.INTER_AREA # Use INTER_AREA for downscaling
             )
             return out_small_img
        else:
             # If min_cell_size is 1 or less, return the full-size processed image
             return processed_full_img


class SaliencyMapPixelizer(Pixelizer):
    """Pixelizer that uses a saliency map (or any grayscale map) to determine pixel sizes."""

    def __init__(
        self,
        min_pixel_size: int = 2,
        max_pixel_size: int = 16,
        map_influence: float = 1.0,
        saliency_gamma: float = 0.5,
    ):
        """
        Initializes SaliencyMapPixelizer.

        Args:
            min_pixel_size: Minimum pixel size for high-saliency regions.
            max_pixel_size: Maximum pixel size for low-saliency regions.
            map_influence: Controls how strongly the saliency map affects pixel size (0.0-1.0).
        """
        self.min_pixel_size = min_pixel_size
        self.max_pixel_size = max_pixel_size
        self.map_influence = np.clip(
            map_influence, 0.0, 1.0
        )
        self.saliency_gamma = max(0.1, saliency_gamma)
        self.pixel_size = min_pixel_size
        
        logger.info(f"saliency_gamma={self.saliency_gamma}, map_influence={self.map_influence}")

    def pixelize(self, img: np.ndarray, saliency_map: np.ndarray = None) -> np.ndarray:
        """
        Applies saliency-based pixelization to the input image.

        Args:
            img: The input image to pixelize.
            saliency_map: Grayscale map where higher values (closer to 255) indicate
                          regions that should have smaller pixels (more detail).
                          If None, uses a uniform middle value.

        Returns:
            Pixelized image with adaptive pixel sizes.
        """
        height, width = img.shape[:2]

        # If no saliency map is provided, raise an error
        if saliency_map is None:
            raise ValueError("Saliency map is required for SaliencyMapPixelizer.")

        # Ensure the saliency map is grayscale and matches the input image size
        if len(saliency_map.shape) > 2:
            saliency_map = cv2.cvtColor(saliency_map, cv2.COLOR_BGR2GRAY)
        saliency_map = cv2.resize(
            saliency_map, (width, height), interpolation=cv2.INTER_NEAREST
        )  # Use nearest-neighbor

        # Create the output image
        output_full = np.zeros_like(img)

        # Divide the image into blocks and process each block (up to max_pixel_size)
        for y in range(0, height, self.max_pixel_size):
            for x in range(0, width, self.max_pixel_size):
                # Define the current block
                block_h = min(self.max_pixel_size, height - y)
                block_w = min(self.max_pixel_size, width - x)

                # Get the block from the image and saliency map
                img_block = img[y : y + block_h, x : x + block_w]
                saliency_block = saliency_map[y : y + block_h, x : x + block_w]

                # Calculate the average saliency for this block
                avg_saliency = np.mean(saliency_block)

                # Determine pixel size based on saliency
                # Map saliency (0-255) to pixel size (max_pixel_size to min_pixel_size)
                # Higher saliency should result in smaller pixels (more detail)
                pixel_size_range = self.max_pixel_size - self.min_pixel_size

                # Calculate pixel size with map influence factor
                if self.map_influence == 0:
                    pixel_size = self.max_pixel_size
                else:
                    # Linear mapping from saliency to pixel size
                    normalized_saliency = avg_saliency / 255.0
                    
                    # Apply gamma to normalized saliency
                    curved_saliency = normalized_saliency ** self.saliency_gamma
                    
                    pixel_size = int(
                        self.max_pixel_size
                        - curved_saliency * pixel_size_range * self.map_influence
                    )

                # Ensure pixel size is within bounds
                pixel_size = max(
                    self.min_pixel_size, min(self.max_pixel_size, pixel_size)
                )

                # Skip if pixel size is larger than the block (can happen near edges)
                if pixel_size > block_w or pixel_size > block_h:
                    pixel_size = min(block_w, block_h)

                # Pixelize this block with the determined pixel size
                # First downscale the block
                new_block_w = max(1, block_w // pixel_size)
                new_block_h = max(1, block_h // pixel_size)

                small_block = cv2.resize(
                    img_block,
                    (new_block_w, new_block_h),
                    interpolation=cv2.INTER_AREA,
                )

                # Then upscale it back to the original block size using INTER_NEAREST
                pixelized_block = cv2.resize(
                    small_block, (block_w, block_h), interpolation=cv2.INTER_NEAREST
                )

                # Place the pixelized block in the output image
                output_full[y : y + block_h, x : x + block_w] = pixelized_block

        if self.min_pixel_size > 1: # Only downscale if min_pixel_size indicates reduction
            target_height = max(1, height // self.min_pixel_size)
            target_width = max(1, width // self.min_pixel_size)
            logger.info(f"Downscaling SaliencyMap output to {target_width}x{target_height}")
            out_small_img = cv2.resize(
                output_full,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA # Use INTER_AREA for downscaling
            )
            return out_small_img
        else:
            # If min_pixel_size is 1 or less, return the full-size processed image
            return output_full
