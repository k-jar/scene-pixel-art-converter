import argparse
import logging
import numpy as np
import cv2
import os
from datetime import datetime
from typing import List, Optional, Tuple, Dict
from config import (
    AdaptiveGridConfig,
    ObjectColorMode,
    OutlineColorMode,
    PosterizeFilterConfig,
    QuantizationMethod,
    PixelizationMethod,
    DenoisingConfig,
    DitheringMethod,
    SaturationFilterConfig,
    ShadowMethod,
    SlicConfig,
    FilterConfig,
    FilterType,
    ContrastFilterConfig,
    SharpenFilterConfig,
    SpecularConfig,
    PixelArtConfig,
    DitheringConfig,
    QuantizationConfig,
    PixelizationConfig,
    EdgeConfig,
    OutlineConfig,
    ShadowConfig,
    BilateralFilterConfig,
    MorphologicalConfig,
    UnsharpMaskFilterConfig,
    VibranceFilterConfig,
)
from quantization import (
    BaseQuantizer,
    create_quantizer,
    CustomPaletteMapper,
)
from pixelization import (
    AdaptiveGridPixelizer,
    Pixelizer,
    NoPixelizer,
    SaliencyMapPixelizer,
    SimplePixelizer,
    SLICPixelizer,
)
from dithering import Ditherer, FloydSteinbergDitherer, OrderedDitherer, RandomDitherer
from image_utils import (
    alpha_blend,
    desaturate_diffuse,
    load_custom_palette,
    load_image,
    stylized_specular,
)
from filters import (
    adjust_contrast,
    adjust_saturation,
    apply_posterize,
    apply_sharpen,
    apply_unsharp_mask,
    apply_vibrance,
)
from metrics import calculate_measures

from outline_processing import OutlineManager

logger = logging.getLogger(__name__)


class PixelArtGenerator:
    """
    Generates pixel art from input passes from Blender.
    """

    def __init__(self, config: PixelArtConfig):
        """
        Initializes PixelArtGenerator with PixelArtConfig.

        Args:
            config: A PixelArtConfig object containing all configurations.
        """
        self.config = config
        self.original_height: int = 0
        self.original_width: int = 0
        self.palette: Optional[List[List[int]]] = None
        self.quantizer = (
            self._create_quantizer()
        )
        self.pixelizer = (
            self._create_pixelizer()
        ) 
        self.outline_manager = OutlineManager(
            self.config.edge, self.config.outline, self.config.pixel_size
        ) 

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PixelArtGenerator":
        """
        Creates a PixelArtGenerator instance from command-line arguments.

        This factory method parses command-line arguments and constructs a
        PixelArtConfig object, which is then used to initialize and return
        a PixelArtGenerator.

        Args:
            args: Parsed command-line arguments (argparse.Namespace).

        Returns:
            A PixelArtGenerator instance.
        """

        # Build filter configurations based on command line arguments
        filter_configs = []
        if args.filter_type == "sharpen":
            filter_configs.append(SharpenFilterConfig(strength=args.sharpen_strength))
        elif args.filter_type == "contrast":
            filter_configs.append(
                ContrastFilterConfig(alpha=args.contrast_alpha, beta=args.contrast_beta)
            )
        elif args.filter_type == "saturation":
            filter_configs.append(SaturationFilterConfig(factor=args.saturation_factor))
        elif args.filter_type == "unsharp_mask":
            filter_configs.append(
                UnsharpMaskFilterConfig(
                    sigma=args.unsharp_mask_sigma, strength=args.unsharp_mask_strength
                )
            )
        elif args.filter_type == "posterize":
            filter_configs.append(PosterizeFilterConfig(levels=args.posterize_levels))
        elif args.filter_type == "vibrance":
            filter_configs.append(VibranceFilterConfig(strength=args.vibrance_strength))

        # Create a PixelArtConfig object from command line arguments
        config = PixelArtConfig(
            pixel_size=args.pixel_size,
            palette_file=args.palette_file,
            use_custom_palette=args.use_custom_palette,
            output_folder=args.output_folder,
            diffuse_strength=args.diffuse_strength,
            specular_strength=args.specular_strength,
            transmission_strength=args.transmission_strength,
            emission_strength=args.emission_strength,
            environment_strength=args.environment_strength,
            desaturation_factor=args.desaturation_factor,
            dithering=DitheringConfig(
                method=(
                    DitheringMethod(args.dithering_method)
                    if args.dithering_method
                    else DitheringMethod.NONE
                ),
                serpentine=args.dithering_serpentine,
                ordered_noise_factor=args.dithering_ordered_noise_factor,
                ordered_bayer_level=args.dithering_ordered_bayer_level,
                random_noise_factor=args.dithering_random_noise_factor,
            ),
            quantization=QuantizationConfig(
                method=QuantizationMethod(args.quantization_method),
                palette_size=args.palette_size,
                num_segments=args.num_segments,
                smoothing_sigma=args.smoothing_sigma,
                quality=args.quality,
            ),
            pixelization=PixelizationConfig(
                method=PixelizationMethod(args.pixelization_method),
                pixel_size=args.pixel_size,
                antialias=args.antialias,
                slic=SlicConfig(segments=args.segments, compactness=args.compactness),
                adaptive_grid=AdaptiveGridConfig(
                    min_cell_size=args.min_cell_size,
                    max_cell_size=args.max_cell_size,
                    max_depth=args.max_depth,
                    variance_threshold=args.variance_threshold,
                ),
            ),
            specular=SpecularConfig(
                use_stylized_specular=args.use_stylized_specular,
                min_specular_area=args.min_specular_area,
                max_specular_area=args.max_specular_area,
                specular_shape=args.specular_shape,
                specular_falloff=args.specular_falloff,
                specular_size_multiplier=args.specular_size_multiplier,
                specular_expansion=args.specular_expansion,
                specular_threshold=args.specular_threshold,
                specular_tint_color=tuple(args.specular_tint_color),
                specular_tint_strength=args.specular_tint_strength,
                specular_intensity_multiplier=args.specular_intensity_multiplier,
                specular_alpha=args.specular_alpha,
            ),
            edge=EdgeConfig(
                use_edges_outlines=args.use_edge_outlining,
                use_depth_edges=args.use_depth_edges,
                use_normal_edges=args.use_normal_edges,
                use_object_edges=args.use_object_edges,
                use_image_edges=args.use_image_edges,
                use_shadow_edges=args.use_shadow_edges,
                edge_dilation_kernel_size=args.edge_dilation_kernel_size,
                depth_edge_threshold1=args.depth_edge_threshold1,
                depth_edge_threshold2=args.depth_edge_threshold2,
                shadow_edge_threshold1=args.shadow_edge_threshold1,
                shadow_edge_threshold2=args.shadow_edge_threshold2,
                normal_edge_threshold=args.normal_edge_threshold,
                image_edge_threshold1=args.image_edge_threshold1,
                image_edge_threshold2=args.image_edge_threshold2,
                use_edge_skeletonization=args.use_edge_skeletonization,
            ),
            outline=OutlineConfig(
                enable_antialiasing=args.enable_antialiasing,
                min_contour_area=args.min_contour_area,
                strong_aa=args.strong_aa,
                weak_aa=args.weak_aa,
                use_skeletonization=args.use_skeletonization,
                outline_color_mode=OutlineColorMode(args.outline_color_mode),
                outline_color=tuple(args.outline_color),
                object_color_mode=ObjectColorMode(args.object_color_mode),
                outline_color_multiplier=args.outline_color_multiplier,
            ),
            shadow=ShadowConfig(
                use_shadows=args.use_shadows,
                shadow_intensity=args.shadow_intensity,
                shadow_threshold=args.shadow_threshold,
                shadow_color=tuple(args.shadow_color),
                shadow_method=ShadowMethod(args.shadow_method),
            ),
            bilateral_filter=BilateralFilterConfig(
                use_image_bilateral_filter=args.use_image_bilateral_filter,
                use_depth_bilateral_filter=args.use_depth_bilateral_filter,
                use_saliency_bilateral_filter=args.use_saliency_bilateral_filter,
                image_d=args.image_d,
                image_sigmaColor=args.image_sigmaColor,
                image_sigmaSpace=args.image_sigmaSpace,
                depth_d=args.depth_d,
                depth_sigmaColor=args.depth_sigmaColor,
                depth_sigmaSpace=args.depth_sigmaSpace,
                saliency_d=args.saliency_d,
                saliency_sigmaColor=args.saliency_sigmaColor,
                saliency_sigmaSpace=args.saliency_sigmaSpace,
            ),
            morphological=MorphologicalConfig(
                use_morphological_closing=args.use_morphological_closing,
                closing_kernel_size=args.closing_kernel_size,
            ),
            filter_config=FilterConfig(filters=filter_configs),
        )
        return cls(config)

    def _create_quantizer(self) -> BaseQuantizer:
        """
        Creates a quantizer based on the configuration.

        Returns:
            A BaseQuantizer instance.
        """
        quant_config = self.config.quantization

        # Create a QuantizationConfig object
        config = QuantizationConfig(
            method=quant_config.method,
            palette_size=quant_config.palette_size,
            num_segments=quant_config.num_segments,
            smoothing_sigma=quant_config.smoothing_sigma,
            quality=quant_config.quality,
            depth_segment_weights=quant_config.depth_segment_weights,
            saliency_segment_weights=quant_config.saliency_segment_weights,
        )
        return create_quantizer(config)

    def _create_pixelizer(self) -> Pixelizer:
        """
        Creates a pixelizer based on the configuration.

        Returns:
            A Pixelizer instance.
        """
        pixel_config = self.config.pixelization
        slic_config = pixel_config.slic
        adaptive_grid_config = pixel_config.adaptive_grid
        saliency_map_config = pixel_config.saliency_map

        # Map pixelization methods to Pixelizer classes
        pixelizer_map = {
            PixelizationMethod.SLIC: SLICPixelizer(slic_config),
            PixelizationMethod.NONE: NoPixelizer(),
            PixelizationMethod.SIMPLE: SimplePixelizer(
                pixel_config.pixel_size, pixel_config.antialias
            ),
            PixelizationMethod.ADAPTIVE_GRID: AdaptiveGridPixelizer(
                min_cell_size=adaptive_grid_config.min_cell_size,
                max_cell_size=adaptive_grid_config.max_cell_size,
                max_depth=adaptive_grid_config.max_depth,
                variance_threshold=adaptive_grid_config.variance_threshold,
            ),
            PixelizationMethod.SALIENCY_MAP: SaliencyMapPixelizer(
                min_pixel_size=saliency_map_config.min_pixel_size,
                max_pixel_size=saliency_map_config.max_pixel_size,
                map_influence=saliency_map_config.map_influence,
                saliency_gamma=saliency_map_config.saliency_gamma,
            ),
        }
        return pixelizer_map.get(
            pixel_config.method, Pixelizer()
        )  # Default to a base Pixelizer

    def _create_ditherer(self, palette: np.ndarray) -> Optional[Ditherer]:
        """
        Creates a ditherer based on the configuration and color palette.

        Args:
            palette: The color palette.

        Returns:
            A Ditherer instance, or None if dithering is disabled.
        """
        dither_config = self.config.dithering

        if dither_config.method != DitheringMethod.NONE:  # Dithering is enabled
            method = dither_config.method
            # Map dithering methods to Ditherer classes.
            ditherer_map = {
                DitheringMethod.FLOYD: FloydSteinbergDitherer(
                    palette, serpentine=dither_config.serpentine
                ),
                DitheringMethod.ORDERED: OrderedDitherer(
                    palette,
                    noise_factor=dither_config.ordered_noise_factor,
                    bayer_level=dither_config.ordered_bayer_level,
                ),
                DitheringMethod.RANDOM: RandomDitherer(
                    palette, noise_factor=dither_config.random_noise_factor
                ),
            }
            return ditherer_map.get(method)  # Return the appropriate ditherer
        else:
            return None  # Dithering is disabled

    def get_palette(self) -> Optional[List[List[int]]]:
        """
        Retrieves the generated or loaded palette.

        Returns:
            The color palette as a list of RGB lists, or None.
        """
        if self.palette:
            return self.palette  # Return cached palette if available
        if (
            self.quantizer
            and self.quantizer.pixel_mapper
            and self.quantizer.pixel_mapper.palette is not None
        ):
            # Return palette from pixel mapper if available
            return self.quantizer.pixel_mapper.palette.tolist()
        return None

    def _apply_quantization(
        self,
        img: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        normal_map_path: Optional[str] = None,
        object_map_path: Optional[str] = None,
        saliency_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Applies quantization based on the configured method.

        Args:
            img: The input image.
            depth_map: Optional depth map.
            normal_map_path: Path to the normal map (not currently used).
            object_map_path: Path to the object map.
            saliency_map: Optional saliency map.

        Returns:
            The quantized image.
        """
        quant_config = self.config.quantization
        method = quant_config.method

        if method == QuantizationMethod.NONE:
            return img  # No quantization

        if method == QuantizationMethod.DEPTH:
            if depth_map is None:
                raise ValueError("Depth map required for depth-based quantization")
            # Resize depth map to match image dimensions.
            depth_map = cv2.resize(
                depth_map,
                (img.shape[1], img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            return self.quantizer.quantize(img, depth_map)  # Quantize with depth map

        elif method == QuantizationMethod.SALIENCY:
            if saliency_map is None:
                raise ValueError("Saliency map required for saliency-based quantization")
            # Resize saliency map to match image dimensions
            saliency_map = cv2.resize(
                saliency_map,
                (img.shape[1], img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            return self.quantizer.quantize(
                img, saliency_map
            )  # Quantize with saliency map
        elif method == QuantizationMethod.OBJECT:
            if object_map_path is None:
                raise ValueError("Object map is required for object-based quantization")
            object_map = load_image(object_map_path)
            return self.quantizer.quantize(img, object_map)

        quantized = self.quantizer.quantize(img)
        if quantized is None or quantized.size == 0:
            raise ValueError(
                "Quantization resulted in an empty image"
            )  # Error on empty image
        return quantized

    def apply_shadows(self, img: np.ndarray, shadow_map_path: str) -> np.ndarray:
        """
        Applies shadows to the image based on a shadow map.

        Args:
            img: The input image.
            shadow_map_path: Path to the shadow map.

        Returns:
            The image with shadows applied.
        """
        shadow_map = load_image(shadow_map_path) if shadow_map_path else None
        if shadow_map is None:
            return img

        logger.info("Applying shadows to the image")

        shadow_color_bgr = tuple(
            reversed(self.config.shadow.shadow_color)
        )  # Reverse for BGR
        shadow_map = cv2.resize(  # Resize to match image dimensions
            shadow_map, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        if len(shadow_map.shape) == 3:  # Convert to grayscale if necessary
            shadow_map = cv2.cvtColor(shadow_map, cv2.COLOR_BGR2GRAY)
        shadow_map = 255 - shadow_map  # Invert the shadow map
        shadow_map = shadow_map.astype(np.float32) / 255.0  # Normalize to [0, 1]

        shadow_method = self.config.shadow.shadow_method
        if (
            shadow_method == ShadowMethod.COLOR_REPLACE
        ):  # Apply color replacement method
            shadow_mask = shadow_map > self.config.shadow.shadow_threshold
            shadowed_img = img.copy()
            shadowed_img[shadow_mask] = shadow_color_bgr  # Replace with shadow color
            return shadowed_img
        elif (
            shadow_method == ShadowMethod.TINTED_DARKEN
        ):  # Apply tinted darken method
            shadow_mask = shadow_map > self.config.shadow.shadow_threshold
            shadow_tint = (
                np.array(shadow_color_bgr, dtype=np.float32) / 255.0
            )  # Normalize tint
            # Apply darkening and tinting
            shadowed_img = img.astype(np.float32) * (
                1.0
                - (
                    shadow_mask[..., np.newaxis]
                    * self.config.shadow.shadow_intensity
                    * (1.0 - shadow_tint)
                )
            )
            shadowed_img = np.clip(shadowed_img, 0, 255).astype(
                np.uint8
            )  # Clip and convert
            return shadowed_img

        # Default to color replace if method is not recognized
        shadow_mask = shadow_map > self.config.shadow.shadow_threshold
        shadowed_img = img.copy()
        shadowed_img[shadow_mask] = shadow_color_bgr
        return shadowed_img

    def apply_filters(self, img: np.ndarray) -> np.ndarray:
        """
        Applies user-selected filters to the image.

        Args:
            img: The input image.

        Returns:
            The filtered image.
        """
        filtered_img = img.copy()
        # Iterate through configured filters and apply them
        for filter_param in self.config.filter_config.filters:
            if filter_param.type == FilterType.SHARPEN:
                assert isinstance(filter_param, SharpenFilterConfig)
                filtered_img = apply_sharpen(filtered_img, filter_param.strength)
            elif filter_param.type == FilterType.CONTRAST:
                assert isinstance(filter_param, ContrastFilterConfig)
                filtered_img = adjust_contrast(
                    filtered_img, filter_param.alpha, filter_param.beta
                )
            elif filter_param.type == FilterType.SATURATION:
                assert isinstance(filter_param, SaturationFilterConfig)
                filtered_img = adjust_saturation(filtered_img, filter_param.factor)
            elif (
                filter_param.type == FilterType.UNSHARP_MASK
            ):
                assert isinstance(filter_param, UnsharpMaskFilterConfig)
                filtered_img = apply_unsharp_mask(
                    filtered_img, filter_param.sigma, filter_param.strength
                )
            elif filter_param.type == FilterType.POSTERIZE:
                assert isinstance(filter_param, PosterizeFilterConfig)
                filtered_img = apply_posterize(filtered_img, filter_param.levels)
            elif filter_param.type == FilterType.VIBRANCE:
                assert isinstance(filter_param, VibranceFilterConfig)
                filtered_img = apply_vibrance(filtered_img, filter_param.strength)
        return filtered_img

    def process(
        self,
        original_image_path: str,
        diffuse_input_path: Optional[str] = None,
        specular_input_path: Optional[str] = None,
        transmission_input_path: Optional[str] = None,
        volume_input_path: Optional[str] = None,
        emission_input_path: Optional[str] = None,
        environment_input_path: Optional[str] = None,
        shadow_map_path: Optional[str] = None,
        depth_map_path: Optional[str] = None,
        normal_map_path: Optional[str] = None,
        object_map_path: Optional[str] = None,
        saliency_map_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, Dict[str, float]]:
        """
        Main processing pipeline for pixel art generation.

        Args:
            original_image_path: Path to the original high-res image.
            diffuse_input_path: Path to the diffuse render pass.
            specular_input_path: Path to the specular render pass.
            transmission_input_path: Path to the transmission pass.
            volume_input_path: Path to the volume pass.
            emission_input_path: Path to the emission pass.
            environment_input_path: Path to the environment pass.
            shadow_map_path: Path to the shadow map.
            depth_map_path: Path to the depth map.
            normal_map_path: Path to the normal map.
            object_map_path: Path to the object ID map.
            saliency_map_path: Path to the saliency map.

        Returns:
            Tuple: (original_image, out_large, out_small, output_path, metrics).
        """
        config = self.config

        # --- Image Loading and Initial Setup ---
        original_image = load_image(original_image_path)
        self.original_height, self.original_width = original_image.shape[:2]

        # Helper function to load optional images.
        def load_optional_image(path):
            return load_image(path) if path else None

        diffuse_input = load_optional_image(
            diffuse_input_path
        ) 
        specular_input = load_optional_image(specular_input_path)
        transmission_input = load_optional_image(transmission_input_path)
        volume_input = load_optional_image(volume_input_path)
        emission_input = load_optional_image(emission_input_path)
        environment_input = load_optional_image(environment_input_path)

        # --- Pre-processing ---
        if (
            diffuse_input is not None and specular_input is not None
        ):
            diffuse_input = desaturate_diffuse(
                diffuse_input, specular_input, factor=config.desaturation_factor
            )

        # --- Combine Input Passes ---
        combined_image = np.zeros_like(
            original_image, dtype=np.float32
        ) 
        input_passes = [
            (diffuse_input, config.diffuse_strength),
            (specular_input, config.specular_strength),
            (transmission_input, config.transmission_strength),
            (volume_input, config.volume_strength),
            (emission_input, config.emission_strength),
            (environment_input, config.environment_strength),
        ]
        # Combine weighted input passes
        for input_pass, strength in input_passes:
            if input_pass is not None:
                combined_image = np.add(
                    combined_image,
                    input_pass.astype(np.float32) * strength,
                    casting="unsafe",
                )
        combined_image = np.clip(combined_image, 0, 255).astype(
            np.uint8
        )  # Clip and convert

        # --- Denoising ---
        if config.denoising.use_denoising:
            combined_image = cv2.fastNlMeansDenoisingColored(
                combined_image,
                None,
                config.denoising.denoising_strength,
                config.denoising.denoising_strength,
                config.denoising.denoising_template_window_size,
                config.denoising.denoising_search_window_size,
            )

        # --- Morphological Operations ---
        processed_image = combined_image.copy()  # Work on a copy
        if (
            config.morphological.use_morphological_closing
        ):  # Morphological closing
            kernel_size = max(1, config.morphological.closing_kernel_size)
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            processed_image = cv2.morphologyEx(processed_image, cv2.MORPH_CLOSE, kernel)

        # --- Bilateral Filtering ---
        bilateral_config = config.bilateral_filter
        if (
            bilateral_config.use_image_bilateral_filter
        ):  # Image bilateral filter
            processed_image = cv2.bilateralFilter(
                processed_image,
                bilateral_config.image_d,
                bilateral_config.image_sigmaColor,
                bilateral_config.image_sigmaSpace,
            )

        depth_map = None
        if depth_map_path:
            depth_map = load_image(depth_map_path, grayscale=True)
            
            if bilateral_config.use_depth_bilateral_filter:
                depth_map = cv2.bilateralFilter(
                    depth_map,
                    bilateral_config.depth_d,
                    bilateral_config.depth_sigmaColor,
                    bilateral_config.depth_sigmaSpace,
                )

        saliency_map_filtered = None
        if saliency_map_path:
            saliency_map = load_image(saliency_map_path, grayscale=True)
            if bilateral_config.use_saliency_bilateral_filter:
                saliency_map_filtered = cv2.bilateralFilter(
                    saliency_map,
                    bilateral_config.saliency_d,
                    bilateral_config.saliency_sigmaColor,
                    bilateral_config.saliency_sigmaSpace,
                )
            else:
                saliency_map_filtered = saliency_map

        # --- Pixelization ---
        if (
            self.config.pixelization.method == PixelizationMethod.SALIENCY_MAP
            and saliency_map_filtered is not None
        ):
            pixelized_image = self.pixelizer.pixelize(
                processed_image, saliency_map_filtered
            )  # Saliency map pixelizer
        else:
            pixelized_image = self.pixelizer.pixelize(
                processed_image
            )  # Other pixelizers

        out_small_img = pixelized_image 
        print(out_small_img.shape)
        
        # Store a copy before quantization (for dithering).
        half_processed_image = out_small_img.copy()

        # --- Quantization ---
        if (
            config.quantization.method != QuantizationMethod.NONE
        ):  # Apply quantization
            out_small_img = self._apply_quantization(
                img=out_small_img,
                depth_map=depth_map,
                normal_map_path=normal_map_path,
                object_map_path=object_map_path,
                saliency_map=saliency_map_filtered,
            )

        # --- Custom Palette Mapping ---
        if (
            config.use_custom_palette and self.config.palette_file
        ):  # Custom palette
            custom_palette = load_custom_palette(self.config.palette_file)
            if custom_palette is not None:
                mapper = CustomPaletteMapper(custom_palette)
                out_small_img = mapper.map_image(out_small_img)
                logger.info(f"Custom palette loaded from {self.config.palette_file}.")
            else:
                logger.warning(
                    f"Custom palette was enabled but file not found: {self.config.palette_file}."
                )

        # --- Palette Generation ---
        # Extract unique colors for palette after quantization/custom palette mapping.
        unique_colors = np.unique(
            out_small_img.reshape(-1, out_small_img.shape[2]), axis=0
        )
        self.palette = unique_colors.tolist()  # Store palette
        used_palette = np.array(self.palette, dtype=np.float32)

        # --- Shadow Application ---
        shadow_map_resized = None
        if (
            config.shadow.use_shadows and shadow_map_path is not None
        ):  # Apply shadows
            shadow_map = load_image(shadow_map_path)
            if shadow_map is not None:
                shadow_map_resized = cv2.resize(  # Resize for consistency
                    shadow_map,
                    (out_small_img.shape[1], out_small_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                if len(shadow_map_resized.shape) == 3:  # Grayscale conversion
                    shadow_map_resized = cv2.cvtColor(
                        shadow_map_resized, cv2.COLOR_BGR2GRAY
                    )
                shadow_map_resized = (
                    255 - shadow_map_resized
                )  # Invert shadow map (for consistency)
                shadow_map_resized = shadow_map_resized.astype(np.float32) / 255.0

                out_small_img = self.apply_shadows(out_small_img, shadow_map_path)

        # --- Dithering ---
        used_palette = np.array(
            self.palette, dtype=np.float32
        )  # Ensure palette for ditherer
        ditherer = self._create_ditherer(used_palette)  # Create ditherer
        if ditherer:  # Apply dithering if ditherer is created

            if self.config.dithering.method != DitheringMethod.NONE:
                out_small_img = ditherer.dither(half_processed_image)
            else:
                out_small_img = ditherer.dither(out_small_img)
            # Map colors to palette again after dithering if quantization is enabled
            if config.quantization.method != QuantizationMethod.NONE:
                out_small_img = self.quantizer.pixel_mapper.map_image(out_small_img)

        # --- Filtering ---
        out_small_img = self.apply_filters(out_small_img)

        # --- Outline Application ---
        if config.edge.use_edges_outlines:
            out_small_img = self.outline_manager.apply_outlines(
                original_image,
                out_small_img,
                depth_map_path,
                normal_map_path,
                object_map_path,
                shadow_map_path,
            )
            
        # --- Specular Highlights ---
        specular_config = config.specular
        if (specular_config.use_stylized_specular and 
            (specular_input is not None or emission_input is not None)
        ):
            # Combine specular and emission for enhanced highlights
            combined_highlight = np.zeros_like(original_image, dtype=np.float32)
            
            # Add specular pass if available
            if specular_input is not None:
                logger.info("Specular input is available, applying specular highlights.")
                combined_highlight = np.add(
                    combined_highlight,
                    specular_input.astype(np.float32) * specular_config.specular_intensity_multiplier,
                    casting="unsafe"
                )
                
            # Add emission pass if available
            if emission_input is not None:
                logger.info("Emission input is available, applying emission highlights.")
                # You can adjust the emission contribution with a multiplier
                emission_factor = 0.8  # Adjust as needed
                combined_highlight = np.add(
                    combined_highlight,
                    emission_input.astype(np.float32) * emission_factor,
                    casting="unsafe"
                )
                
            # Normalize the combined highlights
            combined_highlight = np.clip(combined_highlight, 0, 255).astype(np.uint8)
            
            # Save the combined highlights for debugging
            cv2.imwrite("combined_highlight.png", combined_highlight)
            
            # Apply stylized specular processing
            highlight_mask = stylized_specular(
                combined_highlight,
                min_area=specular_config.min_specular_area,
                max_area=specular_config.max_specular_area,
                shape=specular_config.specular_shape,
                falloff=specular_config.specular_falloff,
                size_multiplier=specular_config.specular_size_multiplier,
                expansion_factor=specular_config.specular_expansion,
                threshold=specular_config.specular_threshold,
                tint_color=specular_config.specular_tint_color,
                tint_strength=specular_config.specular_tint_strength,
                intensity_multiplier=specular_config.specular_intensity_multiplier,
                alpha=specular_config.specular_alpha,
                color_source=processed_image
            )

            if highlight_mask is not None:  # Alpha blend specular highlights
                if self.config.pixelization.method == PixelizationMethod.SALIENCY_MAP and saliency_map_filtered is not None:
                    pixelized_highlight_mask = self.pixelizer.pixelize(highlight_mask, saliency_map_filtered)
                else:
                    pixelized_highlight_mask = self.pixelizer.pixelize(highlight_mask)
                out_small_img = alpha_blend(out_small_img, pixelized_highlight_mask)


        # --- Upscaling ---
        height, width = original_image.shape[:2]
        out_large_img = cv2.resize(  # Upscale to original size
            out_small_img, (width, height), interpolation=cv2.INTER_NEAREST
        )

        # --- Metrics ---
        measures = calculate_measures(
            original_img=original_image,
            processed_img=out_large_img,
            small_img=out_small_img,
        )
        output_path = self._save_output(
            out_large_img, out_small_img, config.output_folder, measures
        ) 

        return original_image, out_large_img, out_small_img, output_path, measures

    def _save_output(
        self,
        out_large_img: np.ndarray,
        out_small_img: np.ndarray,
        output_folder: str,
        measures: Dict[str, float],
    ) -> str:
        """
        Saves the processed images and metrics to the output folder.

        Args:
            out_large_img: Upscaled pixel art image.
            out_small_img: Pixel art image at pixelated resolution.
            output_folder: Output directory.
            measures: Dictionary of image quality metrics.

        Returns:
            Path to the saved large output image.
        """
        timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
        filename = f"{timestamp}_output.png"
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, out_large_img)

        small_img_filename = filename.replace(".png", "_small.png")
        small_img_path = os.path.join(output_folder, small_img_filename)
        cv2.imwrite(small_img_path, out_small_img)

        metrics_filename = filename.replace(".png", "_metrics.txt")
        metrics_path = os.path.join(output_folder, metrics_filename)
        with open(metrics_path, "w") as f: 
            for measure, value in measures.items():
                f.write(f"{measure}: {value}\n")
                
        return output_path