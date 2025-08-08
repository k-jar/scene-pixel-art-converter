from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple, List


class QuantizationMethod(Enum):
    NONE = "none"
    KMEANS = "kmeans"
    DEPTH = "depth"
    SALIENCY = "saliency"
    MODIFIED_MEDIAN_CUT = "modified_median_cut"
    OCTREE = "octree"
    UNIFORM = "uniform"
    MEDIAN_CUT = "median_cut"
    POPULARITY = "popularity"
    OBJECT = "object"


class PixelizationMethod(Enum):
    NONE = "none"
    SIMPLE = "simple"
    SLIC = "slic"
    ADAPTIVE_GRID = "adaptive_grid"
    SALIENCY_MAP = "saliency_map"


class DitheringMethod(Enum):
    NONE = "none"
    FLOYD = "floyd"
    ORDERED = "ordered"
    RANDOM = "random"


class FilterType(Enum):
    NONE = "none"
    SHARPEN = "sharpen"
    CONTRAST = "contrast"
    SATURATION = "saturation"
    UNSHARP_MASK = "unsharp_mask"
    POSTERIZE = "posterize"
    VIBRANCE = "vibrance"


class ShadowMethod(Enum):
    COLOR_REPLACE = "Color Replace"
    TINTED_DARKEN = "Tinted Darken"


class OutlineColorMode(str, Enum):
    SINGLE_COLOR = "Single Color"
    DYNAMIC_COLOR = "Dynamic Color"


class ObjectColorMode(str, Enum):
    NEIGHBORHOOD = "neighborhood"
    OBJECT_AVERAGE = "object_average"


@dataclass
class BaseConfig:
    """Base configuration class."""

    pass


@dataclass
class DenoisingConfig(BaseConfig):
    use_denoising: bool = False
    denoising_strength: int = 10
    denoising_template_window_size: int = 7
    denoising_search_window_size: int = 21


@dataclass
class DitheringConfig(BaseConfig):
    method: DitheringMethod = DitheringMethod.NONE
    serpentine: bool = True
    ordered_noise_factor: float = 0.0
    ordered_bayer_level: int = 2
    random_noise_factor: float = 0.5


@dataclass
class ShadowConfig(BaseConfig):
    use_shadows: bool = False
    shadow_intensity: float = 0.5
    shadow_threshold: float = 0.5
    shadow_color: Tuple[int, int, int] = (41, 37, 90)
    shadow_method: ShadowMethod = ShadowMethod.COLOR_REPLACE


@dataclass
class QuantizationConfig(BaseConfig):
    method: QuantizationMethod = QuantizationMethod.NONE
    palette_size: int = 32
    num_segments: int = 5
    smoothing_sigma: float = 2.0
    quality: int = 1  # For median cut
    depth_segment_weights: Optional[List[float]] = None
    saliency_segment_weights: Optional[List[float]] = None


@dataclass
class PixelizationConfig(BaseConfig):
    method: PixelizationMethod = PixelizationMethod.NONE
    pixel_size: int = 8
    antialias: bool = False
    slic: "SlicConfig" = field(default_factory=lambda: SlicConfig())
    adaptive_grid: "AdaptiveGridConfig" = field(
        default_factory=lambda: AdaptiveGridConfig()
    )
    saliency_map: "SaliencyMapConfig" = field(
        default_factory=lambda: SaliencyMapConfig()
    )


@dataclass
class AdaptiveGridConfig(BaseConfig):
    """Parameters for adaptive grid pixelization."""

    min_cell_size: int = 4
    max_cell_size: int = 16
    max_depth: int = 3
    variance_threshold: float = 20.0


@dataclass
class SaliencyMapConfig(BaseConfig):
    """Parameters for saliency map pixelization."""

    min_pixel_size: int = 2
    max_pixel_size: int = 16
    map_influence: float = 1.0
    saliency_gamma: float = 0.5
    

@dataclass
class SlicConfig(BaseConfig):
    """Parameters for SLIC segmentation."""

    segments: int = 100
    compactness: float = 20.0


@dataclass
class FilterParams(BaseConfig):
    type: FilterType = FilterType.NONE
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SharpenFilterConfig(FilterParams):
    type: FilterType = FilterType.SHARPEN
    strength: float = 1.0


@dataclass
class ContrastFilterConfig(FilterParams):
    type: FilterType = FilterType.CONTRAST
    alpha: float = 1.2
    beta: int = 0


@dataclass
class SaturationFilterConfig(FilterParams):
    type: FilterType = FilterType.SATURATION
    factor: float = 1.5


@dataclass
class UnsharpMaskFilterConfig(FilterParams):
    type: FilterType = FilterType.UNSHARP_MASK
    sigma: float = 1.0  # Gaussian blur sigma
    strength: float = 1.0  # Sharpening strength


@dataclass
class PosterizeFilterConfig(FilterParams):
    type: FilterType = FilterType.POSTERIZE
    levels: int = 4  # Number of levels per channel


@dataclass
class VibranceFilterConfig(FilterParams):
    type: FilterType = FilterType.VIBRANCE
    strength: float = 1.5  # Adjust strength of vibrance


@dataclass
class FilterConfig(BaseConfig):
    filters: List[FilterParams] = field(default_factory=list)


@dataclass
class SpecularConfig(BaseConfig):
    use_stylized_specular: bool = False
    min_specular_area: int = 10
    max_specular_area: int = 100
    specular_shape: str = "circle"
    specular_falloff: float = 0.8
    specular_size_multiplier: float = 1.0
    specular_expansion: int = 1
    specular_threshold: int = 127
    specular_tint_color: Tuple[int, int, int] = (255, 255, 255)
    specular_tint_strength: float = 0.0
    specular_intensity_multiplier: float = 1.0
    specular_alpha: float = 1.0


@dataclass
class EdgeConfig(BaseConfig):
    use_edges_outlines: bool = False
    use_depth_edges: bool = True
    use_normal_edges: bool = True
    use_object_edges: bool = True
    use_image_edges: bool = False
    use_shadow_edges: bool = False
    edge_dilation_kernel_size: int = 1
    depth_edge_threshold1: int = 50
    depth_edge_threshold2: int = 150
    shadow_edge_threshold1: int = 50
    shadow_edge_threshold2: int = 150
    normal_edge_threshold: float = 10.0
    image_edge_threshold1: int = 100
    image_edge_threshold2: int = 200
    use_edge_skeletonization: bool = False


@dataclass
class OutlineConfig(BaseConfig):
    enable_antialiasing: bool = True
    min_contour_area: int = 20
    strong_aa: int = 64
    weak_aa: int = 32
    use_skeletonization: bool = True
    outline_color_mode: OutlineColorMode = OutlineColorMode.SINGLE_COLOR
    outline_color: Tuple[int, int, int] = (0, 0, 0)
    object_color_mode: ObjectColorMode = ObjectColorMode.OBJECT_AVERAGE
    outline_color_multiplier: float = 0.7


@dataclass
class BilateralFilterConfig(BaseConfig):
    use_image_bilateral_filter: bool = False
    use_depth_bilateral_filter: bool = False
    use_saliency_bilateral_filter: bool = False
    image_d: int = 9
    image_sigmaColor: int = 75
    image_sigmaSpace: int = 75
    depth_d: int = 5
    depth_sigmaColor: int = 75
    depth_sigmaSpace: int = 75
    saliency_d: int = 5
    saliency_sigmaColor: int = 75
    saliency_sigmaSpace: int = 75


@dataclass
class MorphologicalConfig(BaseConfig):
    use_morphological_closing: bool = False
    closing_kernel_size: int = 3


@dataclass
class PixelArtConfig(BaseConfig):
    pixel_size: int = 8
    palette_file: Optional[str] = None
    use_custom_palette: bool = False
    output_folder: str = "output"
    diffuse_strength: float = 1.0
    specular_strength: float = 1.0
    transmission_strength: float = 1.0
    emission_strength: float = 1.0
    environment_strength: float = 1.0
    volume_strength: float = 1.0
    desaturation_factor: float = 0.9

    dithering: DitheringConfig = field(default_factory=DitheringConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    pixelization: PixelizationConfig = field(default_factory=PixelizationConfig)
    specular: SpecularConfig = field(default_factory=SpecularConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    outline: OutlineConfig = field(default_factory=OutlineConfig)
    shadow: ShadowConfig = field(default_factory=ShadowConfig)
    bilateral_filter: BilateralFilterConfig = field(
        default_factory=BilateralFilterConfig
    )
    morphological: MorphologicalConfig = field(default_factory=MorphologicalConfig)
    denoising: DenoisingConfig = field(default_factory=DenoisingConfig)
    filter_config: FilterConfig = field(default_factory=FilterConfig)
