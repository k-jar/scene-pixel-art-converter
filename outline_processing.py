import numpy as np
import cv2
from config import EdgeConfig, OutlineConfig, OutlineColorMode, ObjectColorMode
from image_utils import (
    detect_edges_from_greyscale_image,
    detect_edges_from_normal_map,
    detect_edges_from_object_map,
    detect_edges_from_image,
    get_closest_object_color_id,
    get_object_average_color,
    get_object_neighborhood_average_color,
    load_image,
)
from skimage.morphology import skeletonize
from typing import List, Optional, Tuple
import logging

DEFAULT_EDGE_COLOR = (0, 0, 0) 
logger = logging.getLogger(__name__)


class EdgeDetector:
    """Detects edges from various input maps based on configuration."""

    def __init__(self, config: EdgeConfig):
        self.config = config

    def get_combined_edge_mask(
        self,
        image: np.ndarray,
        depth_map_path: Optional[str] = None,
        normal_map_path: Optional[str] = None,
        object_map_path: Optional[str] = None,
        shadow_map_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Generates a combined edge mask from various inputs."""
        edge_config = self.config

        # Load and resize all maps to the target image size
        depth_map = self.load_and_resize(depth_map_path, image.shape, grayscale=True)
        normal_map = self.load_and_resize(normal_map_path, image.shape)
        object_map = self.load_and_resize(object_map_path, image.shape)
        shadow_map = self.load_and_resize(shadow_map_path, image.shape, grayscale=True)

        # Detect edges from each map, if enabled in the config
        depth_edge_mask = (
            detect_edges_from_greyscale_image(
                depth_map,
                edge_config.depth_edge_threshold1,
                edge_config.depth_edge_threshold2,
            )
            if depth_map is not None and edge_config.use_depth_edges
            else None
        )
        normal_edge_mask = (
            detect_edges_from_normal_map(normal_map, edge_config.normal_edge_threshold)
            if normal_map is not None and edge_config.use_normal_edges
            else None
        )
        object_edge_mask = (
            detect_edges_from_object_map(object_map)
            if object_map is not None and edge_config.use_object_edges
            else None
        )
        shadow_edge_mask = (
            detect_edges_from_greyscale_image(
                shadow_map,
                edge_config.shadow_edge_threshold1,
                edge_config.shadow_edge_threshold2,
            )
            if shadow_map is not None and edge_config.use_shadow_edges
            else None
        )
        image_edge_mask = (
            detect_edges_from_image(
                image,
                edge_config.image_edge_threshold1,
                edge_config.image_edge_threshold2,
            )
            if edge_config.use_image_edges
            else None
        )
        
        # save each edge mask
        if depth_edge_mask is not None:
            cv2.imwrite("depth_edge_mask.png", depth_edge_mask.astype(np.uint8) * 255)
        if normal_edge_mask is not None:
            cv2.imwrite("normal_edge_mask.png", normal_edge_mask.astype(np.uint8) * 255)
        if object_edge_mask is not None:
            cv2.imwrite("object_edge_mask.png", object_edge_mask.astype(np.uint8) * 255)

        # Combine all enabled edge masks using OR
        masks = [
            m
            for m in [
                depth_edge_mask,
                normal_edge_mask,
                object_edge_mask,
                shadow_edge_mask,
                image_edge_mask,
            ]
            if m is not None  # Only include masks that were actually created
        ]
        combined_mask = np.logical_or.reduce(masks) if masks else None

        if combined_mask is not None:
            # Only skeletonize if the flag is enabled
            cv2.imwrite("combined_mask_0903.png", combined_mask.astype(np.uint8) * 255)
            
            if self.config.use_edge_skeletonization:
                combined_mask = skeletonize(combined_mask)
                cv2.imwrite(
                    "combined_mask_skeleton_0903.png", combined_mask.astype(np.uint8) * 255
                )
        return combined_mask

    def load_and_resize(
        self, path: Optional[str], target_shape: Tuple[int, int], grayscale: bool = False
    ) -> Optional[np.ndarray]:
        """Loads and resizes an image."""
        if not path:
            return None  # Return None if the path is not provided
        img = load_image(path, grayscale=grayscale)  # Load the image
        # Resize if necessary, using nearest-neighbor interpolation
        if img.shape[:2] != target_shape[:2]:
            img = cv2.resize(
                img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST
            )
        return img


class OutlineProcessor:
    """Applies processing like anti-aliasing to outlines."""

    def __init__(self, config: OutlineConfig, pixel_size: int):
        self.config = config
        self.pixel_size = pixel_size  # Store pixel size for scaling

    def process_edge_map(self, edge_map: np.ndarray) -> np.ndarray:
        """Processes the edge map. Gets connected components, combines, skeletonizes, and applies AA."""

        cv2.imwrite(
            "edge_map_before_outline_process.png", edge_map.astype(np.uint8) * 255
        )

        # Get connected components and combine them
        components = self._get_connected_components(edge_map)
        combined = self._combine_components(components, edge_map.shape)

        # Skeletonize the combined components
        combined = skeletonize(combined)

        cv2.imwrite(
            "edge_map_after_outline_process_noAA.png", combined.astype(np.uint8) * 255
        )

        # Apply anti-aliasing if enabled
        if self.config.enable_antialiasing:
            combined = self._pixel_art_aa(combined)
            # combined = self._pixel_art_aa(edge_map)
            
            cv2.imwrite("edge_map_after_outline_process_AA.png", combined)
        else:
            # Always return uint8
            combined = (combined * 255).astype(np.uint8)

        return combined

    def _get_connected_components(self, edge_map: np.ndarray) -> List[np.ndarray]:
        """Segments the edge map into components using contours."""
        # Ensure the edge map is in the correct format (0-255, uint8)
        edge_map_uint8 = (np.clip(edge_map, 0.0, 1.0) * 255).astype(
            np.uint8
        )  # Clip and convert
        contours, _ = cv2.findContours(
            edge_map_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        components = []
        # Scale the minimum contour area based on pixel size
        min_contour_area = max(
            1, int(self.config.min_contour_area / (self.pixel_size**2))
        )
        for contour in contours:
            # Filter out small contours based on area
            if cv2.contourArea(contour) < min_contour_area:
                continue
            # Create a mask for each contour
            mask = np.zeros_like(edge_map_uint8, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, thickness=1)  # Draw contour on mask
            components.append(mask)
        return components

    def _combine_components(
        self, components: List[np.ndarray], original_shape: Tuple[int, ...]
    ) -> np.ndarray:
        """Combines components into a single image."""
        combined_image = np.zeros(original_shape, dtype=np.uint8)
        # Combine components using maximum
        for comp in components:
            combined_image = np.maximum(combined_image, comp)
        return combined_image

    def _pixel_art_aa(self, component: np.ndarray) -> np.ndarray:
        """Applies anti-aliasing to outlines based on line segment lengths and directions."""
        result = np.zeros_like(component, dtype=np.uint8)  # Initialize with zeros
        rows, cols = component.shape
        binary = component  # Use the boolean array directly

        # Cardinal directions and their diagonal neighbors
        cardinal_directions = {
            "EAST": {"direction": (0, 1), "diagonals": [(-1, 1), (1, 1)]},  # NE, SE
            "SOUTH": {"direction": (1, 0), "diagonals": [(1, 1), (1, -1)]},  # SE, SW
            "WEST": {"direction": (0, -1), "diagonals": [(1, -1), (-1, -1)]},  # SW, NW
            "NORTH": {"direction": (-1, 0), "diagonals": [(-1, -1), (-1, 1)]},  # NW, NE
        }

        def count_segment_length(r: int, c: int, dr: int, dc: int) -> int:
            """Counts the length of a line segment in the given direction."""
            length = 0
            curr_r, curr_c = r, c
            # Continue as long as we're within bounds and on an outline pixel
            while (
                0 <= curr_r < rows
                and 0 <= curr_c < cols
                and binary[curr_r, curr_c]
            ):
                length += 1
                curr_r += dr
                curr_c += dc
            return length

        def is_part_of_line_segment(r: int, c: int, direction: str) -> bool:
            """Check if pixel is part of a line segment in the given direction."""
            dr, dc = cardinal_directions[direction]["direction"]
            # Count segment length in both directions
            forward_length = (
                count_segment_length(r, c, dr, dc) - 1
            )  # -1 to exclude the current pixel
            backward_length = (
                count_segment_length(r, c, -dr, -dc) - 1
            )  # -1 to exclude the current pixel
            # The pixel is part of a line if the total length (including itself) is > 2
            return (forward_length + backward_length + 1) > 2

        def apply_aa(
            r: int, c: int, direction: str, length: int, aa_limit: int = 4
        ) -> None:
            """Apply anti-aliasing."""
            if length <= 1:
                return  # No AA for short segments
            dr, dc = cardinal_directions[direction]["direction"]
            # Calculate AA count, limited by aa_limit
            aa_count = min((length // 2) + 1, aa_limit)
            for i in range(1, aa_count):
                aa_r, aa_c = r + (dr * i), c + (dc * i)
                # Check bounds and if the pixel is an outline pixel
                if 0 <= aa_r < rows and 0 <= aa_c < cols and not binary[aa_r, aa_c]:
                    # Apply strong AA for the first pixel, weak AA for the rest
                    result[aa_r, aa_c] = (
                        self.config.strong_aa if i == 1 else self.config.weak_aa
                    )

        # Process each pixel in the component
        for r in range(rows):
            for c in range(cols):
                if not binary[r, c]:  # Skip non-outline pixels
                    continue

                # Set the outline pixel in the result
                result[r, c] = 255

                # Check which directions this pixel belongs to
                pixel_directions = []
                for direction in cardinal_directions:
                    if is_part_of_line_segment(r, c, direction):
                        pixel_directions.append(direction)

                is_isolated = (
                    len(pixel_directions) == 0
                )  # Check if the pixel is isolated

                # Check each direction and its diagonals
                for direction, data in cardinal_directions.items():
                    dir_dr, dir_dc = data["direction"]

                    # Check diagonal neighbors
                    for diag_dr, diag_dc in data["diagonals"]:
                        nr, nc = r + diag_dr, c + diag_dc
                        # Check if diagonal neighbor is within bounds and an outline pixel
                        if 0 <= nr < rows and 0 <= nc < cols and binary[nr, nc]:
                            # Calculate segment length from the diagonal neighbor
                            segment_length = count_segment_length(nr, nc, dir_dr, dir_dc)

                            # Apply AA if:
                            # 1. Segment length > 1, AND
                            # 2. Either current pixel is part of a line in the same direction,
                            #    OR the current pixel is isolated
                            if segment_length > 1 and (
                                direction in pixel_directions or is_isolated
                            ):
                                apply_aa(r, c, direction, segment_length)

        return result


class Outliner:
    """Applies outlines to an image based on an edge mask and configuration."""

    def __init__(self, config: OutlineConfig):
        self.config = config

    def _get_dynamic_outline_color(
        self,
        img: np.ndarray,
        object_map: np.ndarray,
        depth_map: np.ndarray,
        y: int,
        x: int,
        neighbors: List[Tuple[int, int]],
        depth_tolerance: int,
        max_search_radius: int,
    ) -> np.ndarray:
        """Gets the dynamic outline color based on object and neighborhood."""

        # Get the color ID of the closest object
        object_color_id = get_closest_object_color_id(
            object_map, depth_map, y, x, neighbors, depth_tolerance
        )

        if object_color_id is None:
            return np.array([0, 0, 0], dtype=np.float32)

        # Get average color based on the configured mode
        if self.config.object_color_mode == ObjectColorMode.OBJECT_AVERAGE:
            average_color = get_object_average_color(img, object_map, object_color_id)
        elif self.config.object_color_mode == ObjectColorMode.NEIGHBORHOOD:
            average_color = get_object_neighborhood_average_color(
                img, object_map, y, x, object_color_id, max_search_radius
            )
        else:
            logger.error(f"Invalid ObjectColorMode: {self.config.object_color_mode}")
            return np.array([0, 0, 0], dtype=np.float32)

        if average_color is None:
            return np.array([0, 0, 0], dtype=np.float32)

        # Adjust color by the configured multiplier
        adjusted_color = (average_color * self.config.outline_color_multiplier).astype(
            np.float32
        )
        return np.clip(adjusted_color, 0, 255)  # Make sure color is within valid range

    def apply_outlining(
        self,
        img: np.ndarray,
        edge_mask: np.ndarray,
        object_map: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
        edge_dilation_kernel_size: int = 1,
    ) -> np.ndarray:
        """Overlays outlines based on config"""
        outlined_img = img.copy()  # Create a copy to modify
        outline_color_mode = self.config.outline_color_mode

        # Dilate the edge mask if specified
        if edge_dilation_kernel_size > 0:
            kernel = np.ones(
                (edge_dilation_kernel_size, edge_dilation_kernel_size), np.uint8
            )
            edge_mask = cv2.dilate(edge_mask, kernel, iterations=1)

        # Prepare edge color based on the outline color mode
        if outline_color_mode == OutlineColorMode.SINGLE_COLOR:
            edge_color_bgr = tuple(
                reversed(self.config.outline_color)
            )  # Reverse for BGR
            edge_color_bgr = np.array(edge_color_bgr, dtype=np.float32)
        elif outline_color_mode == OutlineColorMode.DYNAMIC_COLOR:
            # Handle cases where object or depth map is missing
            if object_map is None or depth_map is None:
                logger.warning(
                    "Object map or depth map not provided for dynamic outlining."
                )
                edge_color_bgr = np.array([0, 0, 0], dtype=np.float32)
            else:
                # Get coordinates of edge pixels
                edge_pixels = edge_mask > 0
                y_coords, x_coords = np.where(edge_pixels)
                # Define neighbor offsets
                neighbors = [
                    (-1, -1),
                    (-1, 0),
                    (-1, 1),
                    (0, -1),
                    (0, 1),
                    (1, -1),
                    (1, 0),
                    (1, 1),
                ]
                depth_tolerance = 5  # Depth tolerance for object selection
                max_search_radius = (
                    10  # Maximum search radius for neighborhood color
                )

        # Alpha Blending
        alpha_mask = edge_mask.astype(np.float32) / 255.0

        if outline_color_mode == OutlineColorMode.SINGLE_COLOR:
            # Apply single color outline using alpha blending
            for c in range(3):
                outlined_img[:, :, c] = (
                    edge_color_bgr[c] * alpha_mask
                    + outlined_img[:, :, c] * (1 - alpha_mask)
                ).astype(np.uint8)
        elif outline_color_mode == OutlineColorMode.DYNAMIC_COLOR:
            if (
                object_map is None or depth_map is None
            ):  # Handle missing maps
                for c in range(3):
                    outlined_img[:, :, c] = (
                        edge_color_bgr[c] * alpha_mask
                        + outlined_img[:, :, c] * (1 - alpha_mask)
                    ).astype(np.uint8)
            else:  # Apply dynamic outlining
                for i in range(len(y_coords)):
                    y, x = y_coords[i], x_coords[i]
                    # Get dynamic outline color for each edge pixel
                    adjusted_color = self._get_dynamic_outline_color(
                        img,
                        object_map,
                        depth_map,
                        y,
                        x,
                        neighbors,
                        depth_tolerance,
                        max_search_radius,
                    )
                    alpha = edge_mask[y, x] / 255.0  # Use specific alpha value
                    # Apply dynamic color using alpha blending
                    for c in range(3):
                        outlined_img[y, x, c] = (
                            adjusted_color[c] * alpha
                            + outlined_img[y, x, c] * (1 - alpha)
                        ).astype(np.uint8)
        else:
            logger.error("Unknown outline color mode.")

        return outlined_img


class OutlineManager:
    """Manages the entire outline process: detection, processing, and application."""

    def __init__(
        self, edge_config: EdgeConfig, outline_config: OutlineConfig, pixel_size: int
    ):
        self.edge_detector = EdgeDetector(edge_config)
        self.outline_processor = OutlineProcessor(outline_config, pixel_size)
        self.outliner = Outliner(outline_config)
        self.pixel_size = pixel_size

    def apply_outlines(
        self,
        original_img: np.ndarray,
        small_img: np.ndarray,
        depth_map_path: Optional[str] = None,
        normal_map_path: Optional[str] = None,
        object_map_path: Optional[str] = None,
        shadow_map_path: Optional[str] = None,
    ) -> np.ndarray:
        """Detects, processes, and applies outlines to the image."""

        # 1. Edge Detection (on the original image)
        combined_edge_mask = self.edge_detector.get_combined_edge_mask(
            original_img,
            depth_map_path,
            normal_map_path,
            object_map_path,
            shadow_map_path,
        )
        if combined_edge_mask is None:
            return small_img

        # Dilation before downscaling to preserve edge connectivity, round up to nearest odd number
        kernel_size = max(1, self.outline_processor.pixel_size)
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        combined_edge_mask = cv2.dilate(
            combined_edge_mask.astype(np.uint8), kernel, iterations=1
        )
        
        # Display the dilated edge mask for debugging
        cv2.imwrite("dilated_edge_mask.png", combined_edge_mask.astype(np.uint8) * 255)

        # Process the edge mask
        small_shape = (
            small_img.shape[1],
            small_img.shape[0],
        )  # Get target size (small image)
        # Resize using nearest interpolation
        edge_mask_resized = cv2.resize(
            combined_edge_mask.astype(np.uint8),
            small_shape,
            interpolation=cv2.INTER_NEAREST,
        )
        
        if self.edge_detector.config.use_edge_skeletonization:
            edge_mask_resized = skeletonize(edge_mask_resized)  # Skeletonize, edges must be thin before processing
        
        # Process the resized edge mask
        edge_mask_processed = self.outline_processor.process_edge_map(
            edge_mask_resized
        )

        # Load and resize maps to the small image size
        object_map = self.edge_detector.load_and_resize(object_map_path, small_img.shape)
        depth_map = self.edge_detector.load_and_resize(
            depth_map_path, small_img.shape, grayscale=True
        )

        # Apply outlines to the small image
        outlined_img = self.outliner.apply_outlining(
            small_img,
            edge_mask_processed,
            object_map,
            depth_map, 
            self.edge_detector.config.edge_dilation_kernel_size, 
        )
        return outlined_img