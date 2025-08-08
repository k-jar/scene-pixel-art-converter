import logging
import numpy as np

logger = logging.getLogger(__name__)

class Ditherer:
    """Base class for dithering implementations."""

    def __init__(self, palette: np.ndarray):
        self.palette = palette.astype(np.float32)
        brightness = np.sum(self.palette, axis=1)
        self.darkest_color_index = np.argmin(brightness)

    def _nearest_color_index(self, pixel: np.ndarray) -> int:
        """
        Finds the index of the color in the palette that's closest to the given pixel.
        """
        # Calculate squared differences for each color channel
        diff_r = (self.palette[:, 0] - pixel[0]) ** 2
        diff_g = (self.palette[:, 1] - pixel[1]) ** 2
        diff_b = (self.palette[:, 2] - pixel[2]) ** 2

        # Sum the squared differences to get the total squared distance
        distances = diff_r + diff_g + diff_b

        # Return the index of the color with the minmum distance
        return int(np.argmin(distances))


class FloydSteinbergDitherer(Ditherer):
    """Floyd-Steinberg dithering with optional serpentine scanning."""

    def __init__(self, palette: np.ndarray, serpentine: bool = True):
        super().__init__(palette)
        self.serpentine = serpentine

    def dither(self, img: np.ndarray) -> np.ndarray:
        img_float = img.astype(np.float32)
        height, width = img.shape[:2]
        working_img = img_float.copy()

        for y in range(height):
            # Serpentine scanning:  Go left-to-right on even rows,
            # right-to-left on odd rows.
            if self.serpentine and y % 2:
                x_range = reversed(range(width))
            else:
                x_range = range(width)

            for x in x_range:
                old_pixel = working_img[y, x].copy()  # Get a copy of the original
                new_pixel_index = self._nearest_color_index(old_pixel)
                new_pixel = self.palette[new_pixel_index]
                working_img[y, x] = new_pixel  # Put the new color in the image

                error = old_pixel - new_pixel # Calculate the error

                # Distribute the error to neighboring pixels
                # These fractions are the standard Floyd-Steinberg coefficients
                if x + 1 < width:
                    working_img[y, x + 1] = np.clip(
                        working_img[y, x + 1] + error * (7 / 16.0), 0, 255
                    )
                if y + 1 < height:
                    if x > 0:
                        working_img[y + 1, x - 1] = np.clip(
                            working_img[y + 1, x - 1] + error * (3 / 16.0), 0, 255
                        )
                    working_img[y + 1, x] = np.clip(
                        working_img[y + 1, x] + error * (5 / 16.0), 0, 255
                    )
                    if x + 1 < width:
                        working_img[y + 1, x + 1] = np.clip(
                            working_img[y + 1, x + 1] + error * (1 / 16.0), 0, 255
                        )

        # Convert back to uint8
        return working_img.astype(np.uint8)


class OrderedDitherer(Ditherer):
    """Ordered dithering using a Bayer matrix."""

    def __init__(
        self, palette: np.ndarray, noise_factor: float = 0.0, bayer_level: int = 2
    ):
        super().__init__(palette)
        self.noise_factor = noise_factor
        self.bayer_matrix = self._generate_bayer_matrix(bayer_level)
        self.num_colors = len(palette)

    def _generate_bayer_matrix(self, level: int) -> np.ndarray:
        """Generates a Bayer matrix of a given level (size = 2^level x 2^level)."""
        if level == 0:
            return np.array([[0]])  # Base case: 1x1 matrix

        # Recursive step:  Build the matrix from the previous level
        prev = self._generate_bayer_matrix(level - 1)
        n = prev.shape[0]

        # Create four copies of the previous matrix, scaled and shifted
        m1 = 4 * prev
        m2 = 4 * prev + 2
        m3 = 4 * prev + 3
        m4 = 4 * prev + 1

        # Combine to form the new matrix
        top_row = np.concatenate((m1, m2), axis=1)  # Concatenate horizontally
        bottom_row = np.concatenate((m3, m4), axis=1)
        final_matrix = np.concatenate((top_row, bottom_row), axis=0)  # Concatenate vertically
        return final_matrix

    def dither(self, img: np.ndarray) -> np.ndarray:
        img_float = img.astype(np.float32)
        height, width = img.shape[:2]
        result = np.zeros_like(img_float)
        bayer_size = self.bayer_matrix.shape[0]
        bayer_normalized = self.bayer_matrix / (bayer_size * bayer_size)

        for y in range(height):
            for x in range(width):
                pixel = img_float[y, x].copy()

                if self.noise_factor > 0:
                    noise = (
                        np.random.uniform(-self.noise_factor, self.noise_factor, size=3)
                        * 255
                    )
                    pixel = np.clip(pixel + noise, 0, 255)

                threshold = bayer_normalized[y % bayer_size, x % bayer_size]
                threshold_scaled = threshold * (255 / (self.num_colors))

                quantized_pixel = np.floor(
                    (pixel + threshold_scaled) / (255 / (self.num_colors - 1))
                ) * (255 / (self.num_colors - 1))
                quantized_pixel = np.clip(quantized_pixel, 0, 255)

                index = self._nearest_color_index(quantized_pixel)
                result[y, x] = self.palette[index]

        return result.astype(np.uint8)


class RandomDitherer(Ditherer):
    """Random dithering."""

    def __init__(self, palette: np.ndarray, noise_factor: float = 0.5):
        super().__init__(palette)
        self.noise_factor = noise_factor

    def dither(self, img: np.ndarray) -> np.ndarray:
        noise = (
            np.random.uniform(-self.noise_factor, self.noise_factor, img.shape) * 255
        )
        noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255)

        flat_noisy = noisy_img.reshape(-1, 3)
        distances = np.linalg.norm(self.palette[:, np.newaxis] - flat_noisy, axis=2)
        indices = np.argmin(distances, axis=0)
        quantized = self.palette[indices].reshape(img.shape)
        return quantized.astype(np.uint8)
