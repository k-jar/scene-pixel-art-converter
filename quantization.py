import numpy as np
import cv2
import logging
from abc import ABC, abstractmethod
from scipy import ndimage
from sklearn.cluster import MiniBatchKMeans
from image_utils import normalize_input_map
from octree_quantizer_repo import OctreeQuantizer as ExtOctreeQuantizer
from octree_color import Color
import fast_colorthief
from sklearn.metrics import pairwise_distances_argmin_min
from config import QuantizationMethod, QuantizationConfig
from typing import Optional, List

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 1024  # Default batch size for k-means
BRIGHTNESS_METHOD = "brightness"  # Mapping method based on brightness
LAB_METHOD = "LAB"  # Mapping method based on LAB color space


class PaletteStrategy(ABC):
    """Base class for palette generation strategies."""

    @abstractmethod
    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        pass

    @abstractmethod
    def requires_input_map(self) -> bool:
        """Indicates if the strategy requires an additional input map (e.g., depth, saliency)."""
        pass


class KMeansStrategy(PaletteStrategy):
    """K-means clustering strategy."""

    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Generates a palette using K-means clustering."""
        pixels = img.reshape(-1, 3).astype(
            np.float32
        )  # Reshape image to a list of pixels
        kmeans = MiniBatchKMeans(
            n_clusters=config.palette_size,
            random_state=42,  # For reproducibility
            batch_size=DEFAULT_BATCH_SIZE,
        )
        kmeans.fit(pixels)
        return kmeans.cluster_centers_.astype(np.uint8)  # Return cluster centers as palette

    def requires_input_map(self) -> bool:
        return False


class DepthStrategy(PaletteStrategy):
    """Depth map weighted strategy, also used for saliency."""

    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: np.ndarray
    ) -> np.ndarray:
        """Generates a palette weighted by a depth/saliency map."""
        return self._weighted_palette(img, input_map, config)

    def _weighted_palette(
        self, img: np.ndarray, weight_map: np.ndarray, config: QuantizationConfig
    ) -> np.ndarray:
        """Generates a palette, weighting colors by a provided weight map."""
        # Apply quadratic normalization for depth maps
        use_quadratic = config.method == QuantizationMethod.DEPTH
        weight_map = weight_map.astype(np.float32)
        weight_map = normalize_input_map(weight_map, quadratic=use_quadratic)
    
        # Apply Gaussian smoothing after normalization
        weight_map = ndimage.gaussian_filter(weight_map, sigma=config.smoothing_sigma)

        thresholds = np.linspace(
            0, 1, config.num_segments + 1
        )  # Create segment thresholds
        colors, weights = [], []

        # Determine segment weights based on the quantization method
        segment_weights = (
            config.depth_segment_weights
            if config.method == QuantizationMethod.DEPTH
            else config.saliency_segment_weights
        )
        logger.info(
            f"Using segment weights: {segment_weights} for method: {config.method}"
        )

        # Iterate through segments and collect colors and weights
        for i in range(len(thresholds) - 1):
            mask = (weight_map >= thresholds[i]) & (
                weight_map <= thresholds[i + 1]
            )  # Create mask for current segment
            if np.any(mask):
                pixels = img[mask]
                # Get unique colors and their counts within the segment
                unique_colors, counts = np.unique(
                    pixels.reshape(-1, 3), axis=0, return_counts=True
                )
                segment_weight = segment_weights[i]
                # Assign weights to each unique color (count * segment weight)
                segment_weights_arr = np.full(len(counts), segment_weight)
                colors.extend(unique_colors)
                weights.extend(segment_weights_arr * counts)

        # K-means clustering with optional sample weights
        if not weights:
            logger.warning(
                "No weights provided for KMeans. Fitting without weights."
            )  # Kmeans without weights
            kmeans = MiniBatchKMeans(
                n_clusters=config.palette_size,
                random_state=42,
                batch_size=DEFAULT_BATCH_SIZE,
            )
            kmeans.fit(np.array(colors))
        else:
            # Handle potential NaN or zero weights
            valid_weights = np.nan_to_num(np.array(weights), nan=0.0)
            if np.all(valid_weights == 0):
                kmeans = MiniBatchKMeans(
                    n_clusters=config.palette_size,
                    random_state=42,
                    batch_size=DEFAULT_BATCH_SIZE,
                )
                kmeans.fit(np.array(colors))
            else:
                # Fit KMeans with sample weights
                kmeans = MiniBatchKMeans(
                    n_clusters=config.palette_size,
                    random_state=42,
                    batch_size=DEFAULT_BATCH_SIZE,
                )
                kmeans.fit(np.array(colors), sample_weight=valid_weights)

        return kmeans.cluster_centers_.astype(np.uint8)  # Return cluster centers

    def requires_input_map(self) -> bool:
        return True


class OctreeStrategy(PaletteStrategy):
    """Octree-based quantization strategy."""

    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Generates a palette using octree quantization."""
        pixels = img.reshape(-1, 3)  # Reshape image to a list of pixels
        octree = ExtOctreeQuantizer()  # Initialize octree
        # Add all colors to the octree
        for pixel in pixels:
            octree.add_color(Color(*pixel))
        # Create palette from octree
        return np.array(
            [
                [c.red, c.green, c.blue]
                for c in octree.make_palette(config.palette_size)
            ],
            dtype=np.uint8,
        )

    def requires_input_map(self) -> bool:
        return False


class ModifiedMedianCutStrategy(PaletteStrategy):
    """Modified median cut strategy (fast-colorthief)."""

    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Generates a palette using the fast-colorthief library (modified median cut)."""
        if img.shape[2] == 3:
            img = cv2.cvtColor(
                img, cv2.COLOR_BGR2BGRA
            )  # Ensure 4-channel input for fast_colorthief
        # Use fast_colorthief to get the palette
        palette = fast_colorthief.get_palette(
            img, color_count=config.palette_size+1, quality=config.quality
        )
        return np.array(palette, dtype=np.uint8)

    def requires_input_map(self) -> bool:
        return False


class UniformStrategy(PaletteStrategy):
    """Uniform color distribution strategy."""

    def generate_palette(
        self, img: np.ndarray, config: QuantizationConfig, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Generates a uniformly distributed palette."""
        # Calculate the number of steps per channel
        steps = int(round(config.palette_size ** (1 / 3)))
        step = 256 // steps  # Determine step size
        palette = []

        # Generate colors by iterating through RGB space with the calculated step
        for r in range(0, 256, step):
            for g in range(0, 256, step):
                for b in range(0, 256, step):
                    palette.append([r, g, b])
                    # Stop if the desired palette size is reached
                    if len(palette) >= config.palette_size:
                        return np.array(palette, dtype=np.uint8)
        return np.array(palette, dtype=np.uint8)

    def requires_input_map(self) -> bool:
        return False


class MedianCutStrategy(PaletteStrategy):
    """Median cut strategy implementation."""

    def generate_palette(
        self,
        img: np.ndarray,
        config: QuantizationConfig,
        input_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generates a palette using the median cut algorithm."""
        pixels = img.reshape(-1, 3).astype(np.float32)  # Reshape to list of pixels

        def median_cut(pixel_data, depth):
            """Recursive median cut function."""
            if depth == 0 or len(pixel_data) == 0:
                return [
                    np.mean(pixel_data, axis=0)
                ]  # Return average color at leaf nodes

            # Find the color channel with the largest range
            ranges = pixel_data.max(axis=0) - pixel_data.min(axis=0)
            component = np.argmax(ranges)  # Index of the channel with largest range

            # Sort pixels by the component with the largest range
            pixel_data = pixel_data[pixel_data[:, component].argsort()]
            median_index = len(pixel_data) // 2  # Find median index

            # Recursively split the data at the median
            return median_cut(pixel_data[:median_index], depth - 1) + median_cut(
                pixel_data[median_index:], depth - 1
            )

        # Calculate the recursion depth based on the desired palette size
        depth = int(np.ceil(np.log2(config.palette_size)))
        palette = median_cut(pixels, depth)  # Perform median cut

        # Convert palette to uint8 and handle edge cases (too few or too many colors)
        palette = np.array(palette, dtype=np.uint8)
        if len(palette) > config.palette_size:
            palette = palette[:config.palette_size]  # Truncate if too many colors
        elif len(palette) < config.palette_size:
            # Pad with the last color if too few colors
            last_color = palette[-1] if len(palette) > 0 else np.array([0, 0, 0])
            padding = np.tile(last_color, (config.palette_size - len(palette), 1))
            palette = np.vstack([palette, padding])

        return palette

    def requires_input_map(self) -> bool:
        return False


class PopularityStrategy(PaletteStrategy):
    """Popularity-based palette generation strategy."""

    def generate_palette(
        self,
        img: np.ndarray,
        config: QuantizationConfig,
        input_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generates a palette based on color popularity (most frequent colors)."""
        pixels = img.reshape(-1, 3).astype(np.uint8)  # Reshape to list of pixels
        color_counts = {}
        # Count occurrences of each color
        for pixel in pixels:
            pixel_tuple = tuple(pixel)  # Convert to tuple for dictionary key
            color_counts[pixel_tuple] = color_counts.get(pixel_tuple, 0) + 1

        # Sort colors by frequency (descending)
        sorted_colors = sorted(
            color_counts.items(), key=lambda item: item[1], reverse=True
        )
        # Extract the most frequent colors to form the palette
        palette = [
            np.array(color, dtype=np.uint8)
            for color, _ in sorted_colors[:config.palette_size]
        ]

        # Pad with black if the palette size is not reached
        while len(palette) < config.palette_size:
            palette.append(np.array([0, 0, 0], dtype=np.uint8))

        return np.array(palette)

    def requires_input_map(self) -> bool:
        return False


class ObjectBasedStrategy(PaletteStrategy):
    """Palette strategy for object-based quantization."""

    def generate_palette(
        self,
        img: np.ndarray,
        config: QuantizationConfig,
        input_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generates a palette by considering objects in the object map."""
        if input_map is None:
            raise ValueError("ObjectBasedStrategy requires an object map.")

        # Resize object map if necessary to match image dimensions
        if input_map.shape[:2] != img.shape[:2]:
            input_map = cv2.resize(
                input_map,
                (img.shape[1], img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        pixels = img.reshape(-1, 3)  # Reshape image to a list of pixels
        input_map_flat = input_map.reshape(
            -1, input_map.shape[-1]
        )

        # Identify unique objects and their indices
        unique_objects, object_indices = np.unique(
            input_map_flat, axis=0, return_inverse=True
        )
        num_objects = len(unique_objects)
        # Calculate the size of each object
        object_sizes = np.bincount(object_indices, minlength=num_objects)
        # Sort objects by size (descending)
        sorted_object_indices = np.argsort(object_sizes)[::-1]

        total_palette_size = config.palette_size
        remaining_palette_size = total_palette_size
        palette: List[np.ndarray] = []

        # Iterate through objects, allocating palette colors based on object size
        for obj_index in sorted_object_indices:
            obj_id = unique_objects[obj_index]
            mask = (input_map_flat == obj_id).all(
                axis=1
            )  # Create mask for current object
            object_pixels = pixels[mask]  # Get pixels belonging to the object

            if not len(object_pixels):
                continue  # Skip if the object has no pixels

            # Calculate the proportion of the object's size relative to the total
            object_proportion = object_sizes[obj_index] / np.sum(object_sizes)
            # Determine the number of colors to allocate to this object
            per_object_palette_size = max(
                1, int(round(object_proportion * total_palette_size))
            )
            per_object_palette_size = min(
                per_object_palette_size, remaining_palette_size
            )  # Limit by remaining size

            if not per_object_palette_size:
                continue

            # If object has fewer pixels than allocated colors, use unique colors directly
            if len(object_pixels) <= per_object_palette_size:
                object_palette = np.unique(object_pixels, axis=0)
            else:
                # Otherwise, use K-means to find representative colors
                kmeans = MiniBatchKMeans(
                    n_clusters=per_object_palette_size,
                    random_state=42,
                    batch_size=min(256, len(object_pixels)),  # Limit batch size
                )
                try:
                    kmeans.fit(object_pixels)
                    object_palette = kmeans.cluster_centers_
                except ValueError:
                    # Fallback to unique colors if KMeans fails
                    object_palette = np.unique(object_pixels, axis=0)
                    object_palette = object_palette[:per_object_palette_size]

            palette.extend(object_palette.astype(np.uint8))  # Add object palette
            remaining_palette_size -= len(object_palette)  # Update remaining size
            if remaining_palette_size <= 0:
                break  # Stop if palette is full

        # Convert palette to numpy array and handle edge cases
        palette = np.array(palette)
        if len(palette) > total_palette_size:
            palette = palette[:total_palette_size]  # Truncate if too many colors
        elif len(palette) < total_palette_size:
            # Pad with the last color (or black if empty)
            padding_color = (
                np.array([0, 0, 0], dtype=np.uint8) if len(palette) == 0 else palette[-1]
            )
            padding = np.tile(padding_color, (total_palette_size - len(palette), 1))
            palette = np.vstack([palette, padding])

        return palette.astype(np.uint8)

    def requires_input_map(self) -> bool:
        return True


class PixelMapper:
    """Maps image pixels to palette colors."""

    def __init__(self, palette: np.ndarray):
        self.palette = palette.astype(np.uint8)
        self.palette_lab = self._convert_to_lab(
            self.palette
        ) 
        self.palette_brightness = [
            self._calculate_brightness(c) for c in self.palette
        ]  # Calculate brightness for each palette color

    def map_image(self, img: np.ndarray, method: str = LAB_METHOD) -> np.ndarray:
        """Maps image pixels to the closest color in the palette."""
        if method == LAB_METHOD:
            return self._map_lab(img)
        elif method == BRIGHTNESS_METHOD:
            return self._map_brightness(img)
        raise ValueError(f"Unknown mapping method: {method}")

    def _map_lab(self, img: np.ndarray) -> np.ndarray:
        """Maps pixels to the palette using LAB color space (Euclidean distance)."""
        img_lab = self._convert_to_lab(img)
        height, width = img.shape[:2]
        mapped = np.zeros_like(img_lab)

        # Process in batches for efficiency
        for i in range(0, len(img_lab), DEFAULT_BATCH_SIZE):
            batch = img_lab[i : i + DEFAULT_BATCH_SIZE]
            # Find closest palette color indices using pairwise distances
            closest_indices = pairwise_distances_argmin_min(batch, self.palette_lab)[0]
            mapped[i : i + DEFAULT_BATCH_SIZE] = self.palette[
                closest_indices
            ]  # Assign corresponding palette colors

        return mapped.reshape(height, width, 3)  # Reshape to original image dimensions

    def _map_brightness(self, img: np.ndarray) -> np.ndarray:
        """Maps pixels to the palette based on brightness. More of a stylistic choice."""
        brightness = np.mean(
            img, axis=2
        )  # Calculate brightness for each pixel (grayscale)
        mapped = np.zeros_like(img)

        # Iterate through each pixel and find the closest brightness in the palette
        for i in range(len(img)):
            for j in range(len(img[i])):
                closest = np.argmin(
                    np.abs(self.palette_brightness - brightness[i][j])
                )  # Find closest brightness
                mapped[i][j] = self.palette[closest]  # Assign corresponding color
        return mapped

    def _convert_to_lab(self, colors: np.ndarray) -> np.ndarray:
        """Converts BGR colors to LAB."""
        return cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(
            -1, 3
        )

    def _calculate_brightness(self, color: np.ndarray) -> float:
        """Calculates the brightness of a color (simple average)."""
        return np.mean(color)


class CustomPaletteMapper:
    """Maps an image to a provided custom palette using PixelMapper."""

    def __init__(self, palette: np.ndarray):
        self.pixel_mapper = PixelMapper(palette)

    def map_image(self, img: np.ndarray) -> np.ndarray:
        """Maps the image to the custom palette."""
        return self.pixel_mapper.map_image(img)


class BaseQuantizer:
    """Base class for quantizers."""

    def __init__(self, strategy: PaletteStrategy, config: QuantizationConfig):
        self.strategy = strategy
        self.config = config
        self.pixel_mapper: Optional[PixelMapper] = None

    def quantize(
        self, img: np.ndarray, input_map: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Quantizes the image using the selected strategy and maps pixels."""
        self._validate_inputs(img, input_map)

        # Generate palette using the selected strategy
        palette = self.strategy.generate_palette(img, self.config, input_map)

        self.pixel_mapper = PixelMapper(palette) 
        return self.pixel_mapper.map_image(img)

    def _validate_inputs(
        self, img: np.ndarray, input_map: Optional[np.ndarray]
    ) -> None:
        """Validates input image and input map."""
        if len(img.shape) != 3 or img.shape[2] != 3:
            raise ValueError("Input image must be 3-channel BGR format")
        if self.strategy.requires_input_map() and input_map is None:
            raise ValueError("This quantization method requires an input map")

    def _log_palette(self, palette: np.ndarray) -> None:
        """Logs the generated palette colors."""
        logger.info("Generated palette colors:")
        for i, color in enumerate(palette):
            logger.info(f"Color {i}: {color.tolist()}")


class NoOpQuantizer(BaseQuantizer):
    """Just returns original image."""

    def __init__(self, config: QuantizationConfig):
        super().__init__(None, config)  # No strategy needed

    def quantize(self, img: np.ndarray, *args) -> np.ndarray:
        """Returns the original image."""
        return img


# Dictionary mapping quantization methods to strategy classes
STRATEGY_MAP = {
    QuantizationMethod.KMEANS: KMeansStrategy(),
    QuantizationMethod.DEPTH: DepthStrategy(),
    QuantizationMethod.OCTREE: OctreeStrategy(),
    QuantizationMethod.MODIFIED_MEDIAN_CUT: ModifiedMedianCutStrategy(),
    QuantizationMethod.UNIFORM: UniformStrategy(),
    QuantizationMethod.SALIENCY: DepthStrategy(),  # DepthStrategy also used for saliency
    QuantizationMethod.NONE: None,
    QuantizationMethod.MEDIAN_CUT: MedianCutStrategy(),
    QuantizationMethod.POPULARITY: PopularityStrategy(),
    QuantizationMethod.OBJECT: ObjectBasedStrategy(),
}


def create_quantizer(config: QuantizationConfig) -> BaseQuantizer:
    """Factory function to create quantizers based on config."""
    method = config.method
    if method == QuantizationMethod.NONE:
        return NoOpQuantizer(config)

    strategy = STRATEGY_MAP.get(method)  # Get strategy from the map
    if not strategy:
        raise ValueError(f"Unknown quantization method: {method}")

    return BaseQuantizer(strategy, config)  # Create and return the quantizer