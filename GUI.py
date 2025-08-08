import subprocess
import tkinter as tk
from tkinter import (
    ttk,
    filedialog,
    messagebox,
    scrolledtext,
    IntVar,
    DoubleVar,
    StringVar,
    BooleanVar,
    colorchooser,
)
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
import logging

from scipy import ndimage
from pixel_art_generator import PixelArtGenerator
from config import (
    ContrastFilterConfig,
    DenoisingConfig,
    FilterConfig,
    FilterType,
    ObjectColorMode,
    OutlineColorMode,
    PosterizeFilterConfig,
    QuantizationMethod,
    PixelizationMethod,
    DitheringMethod,
    SaliencyMapConfig,
    SaturationFilterConfig,
    SharpenFilterConfig,
    ShadowMethod,
    PixelArtConfig,
    DitheringConfig,
    QuantizationConfig,
    PixelizationConfig,
    SlicConfig,
    AdaptiveGridConfig,
    SpecularConfig,
    EdgeConfig,
    OutlineConfig,
    ShadowConfig,
    BilateralFilterConfig,
    MorphologicalConfig,
    UnsharpMaskFilterConfig,
    VibranceFilterConfig,
)
from typing import Dict, Optional, List, Tuple
from image_utils import (
    generate_saliency_map,
    auto_canny_thresholds,
    auto_normal_threshold,
    load_image,
    normalize_input_map,
)


# Constants for UI sizes and padding
MAX_DISPLAY_WIDTH = 1200
MAX_DISPLAY_HEIGHT = 600
WINDOW_PADDING = 10
FRAME_PADDING = 10
ELEMENT_PADDING_X = 5
ELEMENT_PADDING_Y = 2
READONLY_ENTRY_WIDTH = 40
STANDARD_ENTRY_WIDTH = 10
COLOR_ENTRY_WIDTH = 8
BUTTON_WIDTH = 8
LABEL_WIDTH = 20

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class TextHandler(logging.Handler):
    """Logging handler to redirect logs to a Tkinter Text widget."""

    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)

        def append():
            self.text_widget.configure(state="normal")
            self.text_widget.insert(tk.END, msg + "\n")
            self.text_widget.configure(state="disabled")
            self.text_widget.see(tk.END)  # Autoscroll

        self.text_widget.after(0, append)


class ImageDisplayWindow(tk.Toplevel):
    """Window to display images."""

    MAX_WIDTH = MAX_DISPLAY_WIDTH
    MAX_HEIGHT = MAX_DISPLAY_HEIGHT

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Image Display")

        # Create temp directory if it doesn't exist
        temp_dir = os.path.join(os.getcwd(), "temp")
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)

        self.canvas = tk.Canvas(self)
        self.hbar = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.vbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(
            xscrollcommand=self.hbar.set, yscrollcommand=self.vbar.set
        )

        self.hbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.original_image_item = None
        self.processed_image_item = None
        self.image_refs = []

    def update_image(
        self,
        original_image: Optional[Image.Image] = None,
        processed_image: Optional[Image.Image] = None,
    ):
        """Updates the images in the display window."""

        max_width = ImageDisplayWindow.MAX_WIDTH
        max_height = ImageDisplayWindow.MAX_HEIGHT
        padding = 20

        total_width = 0
        max_image_height = 0

        images_to_display = []

        if original_image:
            photo, new_width, new_height = self._resize_and_prepare_image(
                original_image, max_width, max_height
            )
            images_to_display.append((photo, total_width))
            total_width += new_width + padding
            max_image_height = max(max_image_height, new_height)

        if processed_image:
            photo, new_width, new_height = self._resize_and_prepare_image(
                processed_image, max_width, max_height
            )
            images_to_display.append((photo, total_width))
            total_width += new_width + padding
            max_image_height = max(max_image_height, new_height)

        total_width += padding
        canvas_height = max_image_height + 2 * padding

        self.canvas.config(
            width=min(total_width, max_width), height=min(canvas_height, max_height)
        )
        self.canvas.config(scrollregion=(0, 0, total_width, canvas_height))

        x_offset = padding
        for i, (photo, _) in enumerate(images_to_display):
            if i == 0:
                if self.original_image_item is not None:
                    self.canvas.delete(self.original_image_item)
                self.original_image_item = self.canvas.create_image(
                    x_offset, padding, anchor=tk.NW, image=photo
                )
            elif i == 1:
                if self.processed_image_item is not None:
                    self.canvas.delete(self.processed_image_item)
                self.processed_image_item = self.canvas.create_image(
                    x_offset, padding, anchor=tk.NW, image=photo
                )
            x_offset += photo.width() + padding

        self.image_refs = [photo for photo, _ in images_to_display]

    def _resize_and_prepare_image(
        self, image: Image.Image, max_width: int, max_height: int
    ) -> Tuple[ImageTk.PhotoImage, int, int]:
        """Resizes an image and converts it to a PhotoImage."""
        scale_x = max_width / image.width
        scale_y = max_height / image.height
        scale = min(scale_x, scale_y, 1.0)  # Prevent upscaling
        new_width = int(image.width * scale)
        new_height = int(image.height * scale)
        resized_image = image.resize((new_width, new_height), Image.Resampling.NEAREST)
        photo = ImageTk.PhotoImage(resized_image)
        return photo, new_width, new_height


class PixelArtGUI(tk.Tk):
    """Main GUI application."""

    def __init__(self):
        super().__init__()
        self.title("Pixel Art Generator")
        self.geometry("800x800")

        self._init_variables()

        self.image_display_window = ImageDisplayWindow(self)
        self._create_widgets()
        self._setup_logger()
        self._initialize_ui_state()

    def _init_variables(self):
        """Initializes all Tkinter variables."""
        # Input paths
        self.original_image_path = StringVar()
        self.diffuse_input_path = StringVar()
        self.specular_input_path = StringVar()
        self.transmission_input_path = StringVar()
        self.volume_input_path = StringVar()
        self.emission_input_path = StringVar()
        self.environment_input_path = StringVar()
        self.output_folder_path = StringVar(value=os.path.join(os.getcwd(), "temp"))
        self.shadow_map_path = StringVar()
        self.depth_map_path = StringVar()
        self.normal_map_path = StringVar()
        self.object_map_path = StringVar()
        self.saliency_map_path = StringVar()
        self.palette_file_path = StringVar()

        # Strengths for each map
        self.diffuse_strength = DoubleVar(value=1.0)
        self.specular_strength = DoubleVar(value=1.0)
        self.transmission_strength = DoubleVar(value=1.0)
        self.volume_strength = DoubleVar(value=1.0)
        self.emission_strength = DoubleVar(value=1.0)
        self.environment_strength = DoubleVar(value=1.0)

        # Initial processing
        self.use_morphological_closing = BooleanVar(value=False)
        self.closing_kernel_size = IntVar(value=3)
        self.use_image_bilateral_filter = BooleanVar(value=False)
        self.image_filter_params = {
            "d": IntVar(value=9),
            "sigmaColor": IntVar(value=75),
            "sigmaSpace": IntVar(value=75),
        }
        self.use_depth_bilateral_filter = BooleanVar(value=True)
        self.depth_filter_params = {
            "d": IntVar(value=5),
            "sigmaColor": IntVar(value=75),
            "sigmaSpace": IntVar(value=75),
        }
        self.use_saliency_bilateral_filter = BooleanVar(value=True)
        self.saliency_filter_params = {
            "d": IntVar(value=5),
            "sigmaColor": IntVar(value=75),
            "sigmaSpace": IntVar(value=75),
        }
        self.use_denoising = BooleanVar(value=False)
        self.denoising_strength = IntVar(value=10)
        self.denoising_template_window_size = IntVar(value=7)
        self.denoising_search_window_size = IntVar(value=21)

        # Method selection dropdown variables
        self.quantization_method = StringVar(value=QuantizationMethod.NONE.value)
        self.pixelization_method = StringVar(value=PixelizationMethod.NONE.value)
        self.dithering_method = StringVar(value=DitheringMethod.NONE.value)

        # Method parameters
        self.pixel_size = IntVar(value=4)
        self.antialias = BooleanVar(value=False)
        self.palette_size = IntVar(value=16)
        self.median_cut_quality = IntVar(value=1)
        self.slic_segments = IntVar(value=100)
        self.slic_compactness = DoubleVar(value=10.0)
        self.depth_num_segments = IntVar(value=5)
        self.depth_smoothing_sigma = DoubleVar(value=2.0)
        self.saliency_num_segments = IntVar(value=5)
        self.saliency_smoothing_sigma = DoubleVar(value=2.0)
        self.adaptive_min_cell_size = IntVar(value=4)
        self.adaptive_max_cell_size = IntVar(value=16)
        self.adaptive_max_depth = IntVar(value=3)
        self.adaptive_variance_threshold = DoubleVar(value=20.0)
        self.use_edge_outlining = BooleanVar(value=False)
        self.use_depth_edges = BooleanVar(value=True)
        self.depth_edge_threshold1 = IntVar(value=50)
        self.depth_edge_threshold2 = IntVar(value=150)
        self.use_normal_edges = BooleanVar(value=True)
        self.normal_edge_threshold = DoubleVar(value=10.0)
        self.use_object_edges = BooleanVar(value=True)
        self.use_shadow_edges = BooleanVar(value=True)
        self.shadow_edge_threshold1 = IntVar(value=50)
        self.shadow_edge_threshold2 = IntVar(value=150)
        self.use_image_edges = BooleanVar(value=False)
        self.image_edge_threshold1 = IntVar(value=100)
        self.image_edge_threshold2 = IntVar(value=200)
        self.use_edge_skeletonization = BooleanVar(value=False)
        self.edge_dilation_kernel_size = IntVar(value=1)
        self.enable_antialiasing = BooleanVar(value=True)
        self.min_contour_area = IntVar(value=20)
        self.strong_aa = IntVar(value=64)
        self.weak_aa = IntVar(value=32)
        self.outline_color_mode = StringVar(value=OutlineColorMode.SINGLE_COLOR.value)
        self.outline_color = StringVar(value="#000000")  # Black
        self.object_color_mode = StringVar(value=ObjectColorMode.NEIGHBORHOOD.value)
        self.outline_color_multiplier = DoubleVar(value=0.7)
        self.selected_filters = []
        self.filter_configs: Dict[str, FilterConfig] = {
            FilterType.NONE.value: FilterConfig(),
            FilterType.SHARPEN.value: SharpenFilterConfig(),
            FilterType.CONTRAST.value: ContrastFilterConfig(),
            FilterType.SATURATION.value: SaturationFilterConfig(),
            FilterType.UNSHARP_MASK.value: UnsharpMaskFilterConfig(),
            FilterType.POSTERIZE.value: PosterizeFilterConfig(),
            FilterType.VIBRANCE.value: VibranceFilterConfig(),
        }
        self.contrast_alpha = DoubleVar(value=1.2)
        self.contrast_beta = IntVar(value=0)
        self.sharpen_strength = DoubleVar(value=1.0)
        self.saturation_factor = DoubleVar(value=1.5)
        self.unsharp_mask_sigma = DoubleVar(value=1.0)
        self.unsharp_mask_strength = DoubleVar(value=0.6)
        self.posterize_levels = IntVar(value=4)
        self.vibrance_strength = DoubleVar(value=1.5)
        self.current_filter = StringVar(value="")
        self.use_stylized_specular = BooleanVar(value=False)
        self.desaturation_factor = DoubleVar(value=0.9)
        self.min_specular_area = IntVar(value=1)
        self.max_specular_area = IntVar(value=10000)
        self.specular_shape = StringVar(value="circle")
        self.specular_falloff = DoubleVar(value=0.8)
        self.specular_size_multiplier = DoubleVar(value=1.0)
        self.specular_expansion = IntVar(value=1)
        self.specular_threshold = IntVar(value=127)
        self.specular_tint_color = StringVar(value="#FFFFFF")  # White
        self.specular_tint_strength = DoubleVar(value=0.0)
        self.specular_intensity_multiplier = DoubleVar(value=1.0)
        self.specular_alpha = DoubleVar(value=1.0)
        self.use_shadows = BooleanVar(value=False)
        self.shadow_intensity = DoubleVar(value=0.5)
        self.shadow_threshold = DoubleVar(value=0.5)
        self.shadow_color = StringVar(
            value="#29255A"
        )  # This is a purplish color in RGB
        self.shadow_method = StringVar(value=ShadowMethod.COLOR_REPLACE.value)
        self.dithering_serpentine = BooleanVar(value=True)
        self.dithering_ordered_noise_factor = DoubleVar(value=0.0)
        self.dithering_random_noise_factor = DoubleVar(value=0.5)
        self.dithering_ordered_bayer_level = IntVar(value=3)
        self.shadow_method = StringVar(value=ShadowMethod.COLOR_REPLACE.value)
        self.use_custom_palette = BooleanVar(value=False)

        # Image data
        self.original_image: Optional[np.ndarray] = None
        self.processed_image: Optional[np.ndarray] = None
        self.small_image: Optional[np.ndarray] = None

        # Depth and saliency segment sliders and weights
        self.depth_sliders: Dict[int, Tuple[tk.Scale, tk.DoubleVar]] = {}
        self.saliency_sliders: Dict[int, Tuple[tk.Scale, tk.DoubleVar]] = {}
        self.depth_segment_weights = self._generate_default_segment_weights(self.depth_num_segments.get())
        self.saliency_segment_weights = self._generate_default_segment_weights(self.saliency_num_segments.get())
        
        self.depth_num_segments.trace_add("write", self.update_num_segments_depth)
        self.saliency_num_segments.trace_add("write", self.update_num_segments_saliency)

        # Saliency map based pixelation parameters
        self.saliency_min_pixel_size = IntVar(value=2)
        self.saliency_max_pixel_size = IntVar(value=16)
        self.saliency_map_influence = DoubleVar(value=1.0)
        self.saliency_gamma = DoubleVar(value=0.5)

    def _create_widgets(self):
        """Creates all GUI widgets."""
        self._create_scrollable_canvas()

        # Frames for each section
        input_frame = self._create_labelframe(
            self.scrollable_frame, "Input Images", row=0
        )
        output_frame = self._create_labelframe(
            self.scrollable_frame, "Output Folder", row=1
        )
        map_frame = self._create_labelframe(
            self.scrollable_frame, "Auxiliary Maps (Optional)", row=2
        )
        initial_processing_frame = self._create_labelframe(
            self.scrollable_frame, "Initial Processing", row=3
        )
        method_frame = self._create_labelframe(self.scrollable_frame, "Methods", row=4)
        param_frame = self._create_labelframe(
            self.scrollable_frame, "Method Parameters", row=5
        )
        depth_param_frame = self._create_labelframe(
            self.scrollable_frame, "Depth Parameters", row=6
        )
        saliency_param_frame = self._create_labelframe(
            self.scrollable_frame, "Saliency Parameters", row=7
        )
        edge_options_frame = self._create_labelframe(
            self.scrollable_frame, "Edge Outlining Options", row=8
        )
        shadow_frame = self._create_labelframe(
            self.scrollable_frame, "Shadow Options", row=9
        )
        specular_frame = self._create_labelframe(
            self.scrollable_frame, "Specular Effects", row=10
        )
        dithering_param_frame = self._create_labelframe(
            self.scrollable_frame, "Dithering Parameters", row=11
        )
        filter_frame = self._create_labelframe(self.scrollable_frame, "Filters", row=12)
        status_frame = self._create_labelframe(
            self.scrollable_frame, "Status Log", row=13
        )
        palette_frame = self._create_labelframe(
            self, "Palette", row=12, column=0, sticky="ew"
        )

        self.depth_param_frame = depth_param_frame
        self.saliency_param_frame = saliency_param_frame
        self.dithering_param_frame = dithering_param_frame
        self.specular_options_frame = ttk.Frame(specular_frame)

        # Create widgets for each section using the frames
        self._create_input_image_section(input_frame)
        self._create_output_folder_section(output_frame)
        self._create_auxiliary_maps_section(map_frame)
        self._create_initial_processing_section(initial_processing_frame)
        self._create_method_selection_section(method_frame)
        self._create_method_parameters_section(param_frame)
        self._create_depth_parameters_section(depth_param_frame)
        self._create_saliency_parameters_section(saliency_param_frame)
        self._create_edge_outlining_section(edge_options_frame)
        self._create_shadow_options_section(shadow_frame)
        self._create_specular_effects_section(specular_frame)
        self._create_dithering_parameters_section(dithering_param_frame)
        self._create_filters_section(filter_frame)
        self._create_status_log_section(status_frame)
        self._create_run_save_buttons()
        self._create_palette_display_section(palette_frame)

        # For scrolling and resizing
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self._configure_grid_weights()

        # Create depth and saliency sliders
        self.create_sliders(
            self.depth_param_frame,
            self.depth_num_segments.get(),
            self.depth_sliders,
            "Depth Segment",
        )
        self.create_sliders(
            self.saliency_param_frame,
            self.saliency_num_segments.get(),
            self.saliency_sliders,
            "Saliency Segment",
        )

    def _create_scrollable_canvas(self):
        """Sets up a scrollable canvas for the main window."""
        self.canvas = tk.Canvas(self)
        self.scrollbar = ttk.Scrollbar(
            self, orient="vertical", command=self.canvas.yview
        )
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.scrollable_frame, anchor="nw"
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas.bind("<Configure>", self.on_canvas_configure)

    def _create_labelframe(self, parent, text, row, column=0, sticky="ew"):
        """Helper for creating a labeled frame."""
        frame = ttk.LabelFrame(parent, text=text)
        frame.grid(
            row=row,
            column=column,
            sticky=sticky,
            padx=FRAME_PADDING,
            pady=FRAME_PADDING,
        )
        return frame
    
    def _validate_entry(self, P, W, var, from_val, to_val):
        """Validation command for scale entries."""
        widget = self.nametowidget(W)
        if P == "":  # Allow empty entry during typing
            return True
        try:
            value = float(P)
            # Check range
            if not (from_val <= value <= to_val):
                widget.bell() # Indicate error
                return False
            return True
        except ValueError:
            widget.bell() # Indicate error
            return False

    def _update_entry_from_scale(self, var, entry_widget):
        """Updates the entry field when the scale is moved."""
        try:
            # Format the value (e.g., 2 decimal places) for display
            formatted_value = f"{var.get():.2f}"
            # Temporarily disable validation to set the value programmatically
            validate_cmd = entry_widget.cget('validatecommand')
            entry_widget.config(validate='none')
            entry_widget.delete(0, tk.END)
            entry_widget.insert(0, formatted_value)
            entry_widget.config(validate='focusout', validatecommand=validate_cmd) # Restore validation
        except Exception:
            # Handle potential errors during formatting or widget access
            pass

    def _update_scale_from_entry(self, var, scale_widget, entry_widget, from_val, to_val):
        """Updates the scale when the entry is modified (e.g., on Enter/FocusOut)."""
        try:
            value_str = entry_widget.get()
            if value_str == "": return # Do nothing if empty
            value = float(value_str)
            # Clamp the value to the valid range for the scale
            clamped_value = max(from_val, min(to_val, value))
            var.set(clamped_value) # This should update the scale via the variable
            # Update the entry itself to show the potentially clamped/formatted value
            self._update_entry_from_scale(var, entry_widget)
        except ValueError:
            # If invalid value somehow got in, reset entry from current variable value
             self._update_entry_from_scale(var, entry_widget)
        except Exception as e:
            logger.error(f"Error updating scale from entry: {e}")


    def _invalid_entry(self):
        """Handles invalid input in the entry (e.g., non-numeric)."""
        # Simple action: just ring the bell. You could add more feedback.
        self.bell()

    def _create_labeled_scale_with_entry(
        self,
        parent,
        label_text,
        variable,
        row,
        column=0,
        from_=0.0,
        to=1.0,
        orient=tk.HORIZONTAL,
        sticky="ew",
        label_width=LABEL_WIDTH,
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
    ):
        """Creates a Label, Scale, and Entry triplet."""
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=column, columnspan=2, sticky=sticky, padx=padx, pady=pady)

        # Label
        label = ttk.Label(frame, text=label_text, width=label_width)
        label.grid(row=0, column=0, sticky="w", padx=(0, padx))

        # Scale
        scale = ttk.Scale(frame, from_=from_, to=to, variable=variable, orient=orient)
        # Need a lambda wrapper to pass the entry widget correctly
        scale.config(command=lambda val, v=variable, e=None: self._update_entry_from_scale(v, e)) # Deferred assignment
        scale.grid(row=0, column=1, sticky="ew", padx=padx)

        # Entry
        vcmd = (self.register(lambda P, W: self._validate_entry(P, W, variable, from_, to)), '%P', '%W')
        invcmd = (self.register(self._invalid_entry),)
        entry = ttk.Entry(
            frame,
            textvariable=variable, # Directly link the variable
            width=6,
            validate='focusout',
            validatecommand=vcmd,
            invalidcommand=invcmd
        )
        entry.grid(row=0, column=2, sticky="e", padx=(padx, 0))

        # Pass the actual entry widget to the scale's command lambda now
        scale.config(command=lambda val, v=variable, e=entry: self._update_entry_from_scale(v, e))

        # Bind Return and FocusOut on Entry to update the scale (and potentially clamp/reformat)
        entry.bind('<Return>', lambda e, v=variable, s=scale, en=entry, f=from_, t=to: self._update_scale_from_entry(v, s, en, f, t))
        entry.bind('<FocusOut>', lambda e, v=variable, s=scale, en=entry, f=from_, t=to: self._update_scale_from_entry(v, s, en, f, t))

        # Initial update of entry
        self._update_entry_from_scale(variable, entry)

        frame.columnconfigure(1, weight=1) # Allow scale to expand

        return frame # Return the container frame

    def _create_checkbutton(
        self,
        parent,
        text,
        variable,
        row,
        column=0,
        command=None,
        sticky="w",
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
    ):
        """Helper for creating a checkbutton."""
        check_button = ttk.Checkbutton(
            parent, text=text, variable=variable, command=command
        )
        check_button.grid(row=row, column=column, sticky=sticky, padx=padx, pady=pady)
        return check_button

    def _create_label(
        self,
        parent,
        text,
        row,
        column=0,
        sticky="w",
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
        width=None,
    ):
        """Helper for creating a label."""
        label = ttk.Label(parent, text=text, width=width)
        label.grid(row=row, column=column, sticky=sticky, padx=padx, pady=pady)
        return label

    def _create_entry(
        self,
        parent,
        textvariable,
        row,
        column=1,
        state=tk.NORMAL,
        width=STANDARD_ENTRY_WIDTH,
        sticky="ew",
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
    ):
        """Helper for creating a entry widget."""
        entry = ttk.Entry(parent, textvariable=textvariable, state=state, width=width)
        entry.grid(row=row, column=column, sticky=sticky, padx=padx, pady=pady)
        return entry

    def _create_button(
        self,
        parent,
        text,
        command,
        row,
        column=0,
        sticky="w",
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
        columnspan=1,
    ):
        """Helper for creating a button."""
        button = ttk.Button(parent, text=text, command=command, width=BUTTON_WIDTH)
        button.grid(
            row=row,
            column=column,
            sticky=sticky,
            padx=padx,
            pady=pady,
            columnspan=columnspan,
        )
        return button

    def _create_combobox(
        self,
        parent,
        textvariable,
        values,
        row,
        column=1,
        state="readonly",
        sticky="w",
        padx=ELEMENT_PADDING_X,
        pady=ELEMENT_PADDING_Y,
        bind_event=None,
    ):
        """Helper for creating a combobox."""
        combo = ttk.Combobox(
            parent, textvariable=textvariable, values=values, state=state
        )
        combo.grid(row=row, column=column, sticky=sticky, padx=padx, pady=pady)
        if bind_event and isinstance(bind_event, tuple) and len(bind_event) == 2:
            combo.bind(bind_event[0], bind_event[1])
        return combo

      
    def _create_map_entry_row(
        self, parent_frame, label_text, path_var, row_num # Remove strength_var
    ):
        """Creates a row for map selection (Label, Entry, Browse, Reset, Open, Edit)."""
        frame = ttk.Frame(parent_frame)
        # Span fewer columns now as strength slider is separate
        frame.grid(
            row=row_num,
            column=0, # Start in column 0
            columnspan=6, # Adjust span as needed (was 4, now maybe 6 without strength?)
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        self._create_label(frame, label_text, row=0, column=0, sticky="w", width=LABEL_WIDTH) # Give label consistent width
        entry = self._create_entry(
            frame, path_var, row=0, column=1, state="readonly", width=25, sticky="ew"
        )
        self._create_button(
            frame,
            "Browse",
            lambda p=path_var, l=label_text: self.browse_map(p, l), # Use lambda default args
            row=0,
            column=2,
            sticky="w",
        )
        self._create_button(
            frame, "Reset", lambda p=path_var: p.set(""), row=0, column=3, sticky="w" # Use lambda default args
        )
        self._create_button(
            frame,
            "Open",
            lambda p=path_var: self.open_image(p.get()), # Use lambda default args
            row=0,
            column=4,
            sticky="w",
        )

        # Edit button logic remains the same
        if "Depth" in label_text:
            self._create_button(
                frame,
                "Edit",
                lambda p=path_var: self.edit_map(p, "depth"), # Use lambda default args
                row=0,
                column=5,
                sticky="w",
                padx=ELEMENT_PADDING_X,
            )
        elif "Saliency" in label_text:
            self._create_button(
                frame,
                "Edit",
                lambda p=path_var: self.edit_map(p, "saliency"), # Use lambda default args
                row=0,
                column=5,
                sticky="w",
                padx=ELEMENT_PADDING_X,
            )

        frame.columnconfigure(1, weight=1) # Entry expands

    
    def _create_bilateral_filter_controls(self, parent_frame, param_dict):
        """Creates widgets for bilateral filter parameters."""
        frame = ttk.Frame(parent_frame)
        frame.grid(
            row=0, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

        self._create_label(frame, "d:", row=0, column=0, sticky="w")
        self._create_entry(frame, param_dict["d"], row=0, column=1, width=5, sticky="w")

        self._create_label(frame, "sigmaColor:", row=0, column=2, sticky="w")
        self._create_entry(
            frame, param_dict["sigmaColor"], row=0, column=3, width=5, sticky="w"
        )

        self._create_label(frame, "sigmaSpace:", row=0, column=4, sticky="w")
        self._create_entry(
            frame, param_dict["sigmaSpace"], row=0, column=5, width=5, sticky="w"
        )
        return frame

    def create_threshold_frame(self, parent, label_text, variable, is_int=False, row=0):
        """Creates a frame for a threshold parameter, widget type depends on is_int."""
        frame = ttk.Frame(parent)
        frame.grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        # For integer thresholds use a different range than for float thresholds
        if is_int:
            from_val = 0
            to_val = 255
            self._create_labeled_scale_with_entry(
                frame,
                label_text,
                variable,
                row=0,
                column=0,
                from_=from_val,
                to=to_val,
                label_width=LABEL_WIDTH
            )
        else:
            from_val = 0.0
            to_val = 180.0  # For angle thresholds like normals
            self._create_labeled_scale_with_entry(
                frame,
                label_text,
                variable,
                row=0, 
                column=0,
                from_=from_val,
                to=to_val,
                label_width=LABEL_WIDTH
            )

        frame.columnconfigure(1, weight=1)
        return frame

    def _create_parameter_row(self, parent, name, label_text, variable, row_num):
        """Helper function for adding a parameter row with label and entry/checkbox."""
        frame = ttk.Frame(parent)
        frame.grid(
            row=row_num,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        self._create_label(
            frame, label_text, row=0, column=0, sticky="w", width=LABEL_WIDTH
        )
        if isinstance(variable, IntVar) or isinstance(variable, DoubleVar):
            entry = self._create_entry(
                frame, variable, row=0, column=1, width=STANDARD_ENTRY_WIDTH, sticky="w"
            )
            self.param_widgets[name] = (frame, entry)
        elif isinstance(variable, BooleanVar):
            checkbox = self._create_checkbutton(
                frame, text="", variable=variable, row=0, column=1, sticky="w"
            )
            self.param_widgets[name] = (frame, checkbox)

    def _create_outline_parameter_row(
        self, parent, name, label_text, variable, row_num
    ):
        """Helper function to add parameter widgets for OutlineProcessor."""
        frame = ttk.Frame(parent)
        frame.grid(
            row=row_num,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        
        if name in ["strong_aa", "weak_aa"]:
            # These are integers with a typical range of 0-255
            self._create_labeled_scale_with_entry(
                frame,
                label_text,
                variable,
                row=0,
                column=0,
                from_=0,
                to=255,
                label_width=LABEL_WIDTH
            )
        elif name == "min_contour_area":
            # Min contour area is typically 0-100
            self._create_labeled_scale_with_entry(
                frame,
                label_text,
                variable,
                row=0,
                column=0,
                from_=0,
                to=1000,
                label_width=LABEL_WIDTH
            )
        elif isinstance(variable, BooleanVar):
            if name == "enable_antialiasing":
                checkbox = self._create_checkbutton(
                    frame, text=label_text, variable=variable, row=0, column=0, sticky="w"
                )
            else:
                checkbox = self._create_checkbutton(
                    frame, text="", variable=variable, row=0, column=1, sticky="w"
                )
            self.outline_param_widgets[name] = (frame, checkbox)
        else:
            # Keep the default for other types
            entry = self._create_entry(
                frame, variable, row=0, column=1, width=STANDARD_ENTRY_WIDTH, sticky="w"
            )
            self.outline_param_widgets[name] = (frame, entry)

    def _create_input_image_section(self, parent_frame):
        """Creates input image selection widgets."""
        # Combined Input (no strength slider)
        self._create_map_entry_row(
            parent_frame,
            "Combined Input (Eval)", # Shortened label
            self.original_image_path,
            row_num=0,
        )

        # Input passes with strength sliders
        input_passes = [
            ("Diffuse Input", self.diffuse_input_path, self.diffuse_strength, 1),
            ("Specular Input", self.specular_input_path, self.specular_strength, 2),
            ("Transmission Input", self.transmission_input_path, self.transmission_strength, 3),
            ("Volume Input", self.volume_input_path, self.volume_strength, 4),
            ("Emission Input", self.emission_input_path, self.emission_strength, 5),
            ("Environment Input", self.environment_input_path, self.environment_strength, 6),
        ]

        # Create container frame to better manage grid layout
        map_strength_frame = ttk.Frame(parent_frame)
        map_strength_frame.grid(row=1, column=0, sticky="ew")
        map_strength_frame.columnconfigure(0, weight=1) # Column for map row
        map_strength_frame.columnconfigure(1, weight=1) # Column for strength slider

        for label, path_var, strength_var, row in input_passes:
             # Create the map selection part in column 0
            self._create_map_entry_row(
                map_strength_frame,
                label,
                path_var,
                row_num=row,
            )
            # Create the strength slider part in column 1 of the same row
            self._create_labeled_scale_with_entry(
                map_strength_frame,
                "Strength:",
                strength_var,
                row=row, # Use same row number
                column=6, # Place in the second column
                from_=0.0,
                to=2.0, # Allow boosting slightly
                label_width=8 # Shorter label for strength
            )

    def _create_output_folder_section(self, parent_frame):
        """Creates output folder selection widgets."""
        self._create_button(
            parent_frame,
            "Browse",
            self.browse_output_folder,
            row=0,
            column=0,
            sticky="w",
        )
        self._create_entry(
            parent_frame,
            self.output_folder_path,
            row=0,
            column=1,
            state="readonly",
            width=READONLY_ENTRY_WIDTH,
            sticky="ew",
        )
        parent_frame.columnconfigure(1, weight=1)

    def _create_auxiliary_maps_section(self, parent_frame):
        """Creates auxiliary maps selection widgets."""
        self.shadow_map_entry = self._create_map_entry_row(
            parent_frame, "Shadow Map", self.shadow_map_path, row_num=0
        )
        self.depth_map_entry = self._create_map_entry_row(
            parent_frame, "Depth Map", self.depth_map_path, row_num=1
        )
        self.normal_map_entry = self._create_map_entry_row(
            parent_frame, "Normal Map", self.normal_map_path, row_num=2
        )
        self.object_map_entry = self._create_map_entry_row(
            parent_frame, "Object Map", self.object_map_path, row_num=3
        )
        self.saliency_map_entry = self._create_map_entry_row(
            parent_frame, "Saliency Map", self.saliency_map_path, row_num=4
        )
        self.palette_file_entry = self._create_map_entry_row(
            parent_frame, "Palette File", self.palette_file_path, row_num=5
        )
        self._create_button(
            parent_frame,
            "Generate Saliency Map",
            self.generate_saliency_map,
            row=6,
            column=0,
            columnspan=4,
            sticky="ew",
        )
        parent_frame.columnconfigure(0, weight=1)

    def _create_initial_processing_section(self, parent_frame):
        """Creates initial processing options widgets."""

        # Denoising
        self.denoising_frame = ttk.Frame(parent_frame)
        self.denoising_frame.grid(
            row=0, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

        self._create_checkbutton(
            self.denoising_frame,
            "Apply Denoising",
            self.use_denoising,
            row=0,
            column=0,
            sticky="w",
            command=self.update_initial_processing_visibility,
        )

        self.denoising_params_frame = ttk.Frame(self.denoising_frame)
        self.denoising_params_frame.grid(
            row=0, column=1, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

        self._create_label(
            self.denoising_params_frame, "Strength:", row=0, column=0, sticky="w"
        )
        self._create_entry(
            self.denoising_params_frame,
            self.denoising_strength,
            row=0,
            column=1,
            width=5,
            sticky="w",
        )

        self._create_label(
            self.denoising_params_frame, "Template Window:", row=1, column=0, sticky="w"
        )
        self._create_entry(
            self.denoising_params_frame,
            self.denoising_template_window_size,
            row=1,
            column=1,
            width=5,
            sticky="w",
        )

        self._create_label(
            self.denoising_params_frame, "Search Window:", row=2, column=0, sticky="w"
        )
        self._create_entry(
            self.denoising_params_frame,
            self.denoising_search_window_size,
            row=2,
            column=1,
            width=5,
            sticky="w",
        )

        # Morphological closing
        closing_frame = ttk.Frame(parent_frame)
        closing_frame.grid(
            row=1, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_checkbutton(
            closing_frame,
            "Apply Image Closing",
            self.use_morphological_closing,
            row=0,
            column=0,
            sticky="w",
        )
        self._create_entry(
            closing_frame,
            self.closing_kernel_size,
            row=0,
            column=1,
            width=5,
            sticky="w",
        )

        # Bilateral filter for combined image
        self.image_bilateral_frame = ttk.Frame(parent_frame)
        self.image_bilateral_frame.grid(
            row=2, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_checkbutton(
            self.image_bilateral_frame,
            "Apply Bilateral Filter on Combined Image",
            self.use_image_bilateral_filter,
            row=0,
            column=0,
            sticky="w",
            command=self.update_initial_processing_visibility,
        )
        self.image_bilateral_params_frame = self._create_bilateral_filter_controls(
            self.image_bilateral_frame, self.image_filter_params
        )
        self.image_bilateral_params_frame.grid(
            row=0, column=1, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

        # Bilateral filter for depth map
        self.depth_bilateral_frame = ttk.Frame(parent_frame)
        self.depth_bilateral_frame.grid(
            row=3, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_checkbutton(
            self.depth_bilateral_frame,
            "Apply Bilateral Filter on Depth Map",
            self.use_depth_bilateral_filter,
            row=0,
            column=0,
            sticky="w",
            command=self.update_initial_processing_visibility,
        )
        self.depth_bilateral_params_frame = self._create_bilateral_filter_controls(
            self.depth_bilateral_frame, self.depth_filter_params
        )
        self.depth_bilateral_params_frame.grid(
            row=0, column=1, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

        # Bilateral filter for saliency map
        self.saliency_bilateral_frame = ttk.Frame(parent_frame)
        self.saliency_bilateral_frame.grid(
            row=4, column=0, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_checkbutton(
            self.saliency_bilateral_frame,
            "Apply Bilateral Filter on Saliency Map",
            self.use_saliency_bilateral_filter,
            row=0,
            column=0,
            sticky="w",
            command=self.update_initial_processing_visibility,
        )
        self.saliency_bilateral_params_frame = self._create_bilateral_filter_controls(
            self.saliency_bilateral_frame, self.saliency_filter_params
        )
        self.saliency_bilateral_params_frame.grid(
            row=0, column=1, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )

    def _create_method_selection_section(self, parent_frame):
        """Creates method selection comboboxes."""
        self._create_label(parent_frame, "Quantization:", row=0, column=0, sticky="w")
        self._create_combobox(
            parent_frame,
            self.quantization_method,
            [m.value for m in QuantizationMethod],
            row=0,
            column=1,
            bind_event=("<<ComboboxSelected>>", self.update_parameter_visibility),
        )

        self._create_checkbutton(
            parent_frame,
            "Use Custom Palette",
            self.use_custom_palette,
            row=0,
            column=2,
            sticky="w",
        )

        self._create_label(parent_frame, "Pixelization:", row=1, column=0, sticky="w")
        self._create_combobox(
            parent_frame,
            self.pixelization_method,
            [m.value for m in PixelizationMethod],
            row=1,
            column=1,
            bind_event=("<<ComboboxSelected>>", self.update_parameter_visibility),
        )

        self._create_label(parent_frame, "Dithering:", row=2, column=0, sticky="w")
        self.dithering_combo = self._create_combobox(
            parent_frame,
            self.dithering_method,
            [m.value for m in DitheringMethod],
            row=2,
            column=1,
            bind_event=("<<ComboboxSelected>>", self.update_parameter_visibility),
        )

    def _create_method_parameters_section(self, parent_frame):
        """Creates method parameter widgets."""
        self.param_widgets = {}  # Store parameter widgets for setting visibility

        # Simple pixeliation parameters
        self._create_parameter_row(
            parent_frame, "pixel_size", "Pixel Size:", self.pixel_size, row_num=0
        )
        self._create_parameter_row(
            parent_frame, "antialias", "Antialias:", self.antialias, row_num=1
        )

        # Shared parameters
        self._create_parameter_row(
            parent_frame, "palette_size", "Palette Size:", self.palette_size, row_num=2
        )

        # Median Cut parameters
        self._create_parameter_row(
            parent_frame,
            "median_cut_quality",
            "Median Cut Quality (1-10):",
            self.median_cut_quality,
            row_num=3,
        )

        # SLIC parameters
        self._create_parameter_row(
            parent_frame,
            "slic_segments",
            "SLIC Segments:",
            self.slic_segments,
            row_num=4,
        )
        self._create_parameter_row(
            parent_frame,
            "slic_compactness",
            "SLIC Compactness:",
            self.slic_compactness,
            row_num=5,
        )

        # Adaptive grid pixelization parameters
        self._create_parameter_row(
            parent_frame,
            "adaptive_min_cell_size",
            "Min Cell Size:",
            self.adaptive_min_cell_size,
            row_num=6,
        )
        self._create_parameter_row(
            parent_frame,
            "adaptive_max_cell_size",
            "Max Cell Size:",
            self.adaptive_max_cell_size,
            row_num=7,
        )
        self._create_parameter_row(
            parent_frame,
            "adaptive_max_depth",
            "Max Depth:",
            self.adaptive_max_depth,
            row_num=8,
        )
        self._create_parameter_row(
            parent_frame,
            "adaptive_variance_threshold",
            "Variance Threshold:",
            self.adaptive_variance_threshold,
            row_num=9,
        )

        # Saliency map based pixelization parameters
        self.saliency_map_param_frame = ttk.Frame(parent_frame)
        self.saliency_map_param_frame.grid(
            row=10,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        self._create_parameter_row(
            self.saliency_map_param_frame,
            "saliency_min_pixel_size",
            "Min Pixel Size:",
            self.saliency_min_pixel_size,
            row_num=0,
        )
        self._create_parameter_row(
            self.saliency_map_param_frame,
            "saliency_max_pixel_size",
            "Max Pixel Size:",
            self.saliency_max_pixel_size,
            row_num=1,
        )
        self._create_parameter_row(
            self.saliency_map_param_frame,
            "saliency_map_influence",
            "Map Influence:",
            self.saliency_map_influence,
            row_num=2,
        )
        self._create_parameter_row(
            self.saliency_map_param_frame,
            "saliency_gamma",
            "Saliency Gamma:",
            self.saliency_gamma,
            row_num=3, # Adjust row_num as needed
        )

    def _create_depth_parameters_section(self, parent_frame):
        """Creates depth quantization parameter widgets."""
        self._create_parameter_row(
            parent_frame,
            "depth_num_segments",
            "Depth Num Segments:",
            self.depth_num_segments,
            row_num=0,
        )
        self._create_parameter_row(
            parent_frame,
            "depth_smoothing_sigma",
            "Depth Smoothing Sigma:",
            self.depth_smoothing_sigma,
            row_num=1,
        )
        self._create_button(
            parent_frame,
            "Visualize Segment (Depth)",
            lambda: self.visualize_segment("depth"),
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
        )

    def _create_saliency_parameters_section(self, parent_frame):
        """Creates saliency quantization parameter widgets."""
        self._create_parameter_row(
            parent_frame,
            "saliency_num_segments",
            "Saliency Num Segments:",
            self.saliency_num_segments,
            row_num=0,
        )
        self._create_parameter_row(
            parent_frame,
            "saliency_smoothing_sigma",
            "Saliency Smoothing Sigma:",
            self.saliency_smoothing_sigma,
            row_num=1,
        )
        self._create_button(
            parent_frame,
            "Visualize Segment (Saliency)",
            lambda: self.visualize_segment("saliency"),
            row=2,
            column=0,
            columnspan=2,
            sticky="",
        )

    def _create_edge_outlining_section(self, parent_frame):
        """Creates edge outlining options widgets."""
        self._create_checkbutton(
            parent_frame,
            "Use Edge Outlining",
            self.use_edge_outlining,
            row=0,
            column=0,
            sticky="w",
            command=self.update_edge_options_visibility,
        )

        self.edge_contents_frame = ttk.Frame(parent_frame)
        self.edge_contents_frame.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        
        self.use_edge_skeletonization = BooleanVar(value=False)
        self._create_checkbutton(
            self.edge_contents_frame,
            "Use Edge Skeletonization",
            self.use_edge_skeletonization,
            row=0,
            column=1,
            sticky="w",
        )

        self._create_checkbutton(
            self.edge_contents_frame,
            "Depth Map Edges",
            self.use_depth_edges,
            row=0,
            column=0,
            sticky="w",
            command=self.update_edge_threshold_visibility,
        )
        self.depth_edge_threshold_frame1 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Depth Canny Threshold 1:",
            self.depth_edge_threshold1,
            is_int=True,
            row=1,
        )
        self.depth_edge_threshold_frame2 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Depth Canny Threshold 2:",
            self.depth_edge_threshold2,
            is_int=True,
            row=2,
        )

        self._create_checkbutton(
            self.edge_contents_frame,
            "Normal Map Edges",
            self.use_normal_edges,
            row=3,
            column=0,
            sticky="w",
            command=self.update_edge_threshold_visibility,
        )
        self.normal_edge_threshold_frame = ttk.Frame(self.edge_contents_frame)
        self.normal_edge_threshold_frame.grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        self._create_labeled_scale_with_entry(
            self.normal_edge_threshold_frame,
            "Normal Threshold (degrees):",
            self.normal_edge_threshold,
            row=0,
            column=0,
            from_=0.0,
            to=180.0,
            label_width=LABEL_WIDTH
        )

        self._create_checkbutton(
            self.edge_contents_frame,
            "Object Map Edges",
            self.use_object_edges,
            row=5,
            column=0,
            sticky="w",
        )
        self._create_checkbutton(
            self.edge_contents_frame,
            "Shadow Map Edges",
            self.use_shadow_edges,
            row=6,
            column=0,
            sticky="w",
            command=self.update_edge_threshold_visibility,
        )
        self.shadow_edge_threshold_frame1 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Shadow Canny Threshold 1:",
            self.shadow_edge_threshold1,
            is_int=True,
            row=7,
        )
        self.shadow_edge_threshold_frame2 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Shadow Canny Threshold 2:",
            self.shadow_edge_threshold2,
            is_int=True,
            row=8,
        )

        self._create_checkbutton(
            self.edge_contents_frame,
            "Image Edges",
            self.use_image_edges,
            row=9,
            column=0,
            sticky="w",
            command=self.update_edge_threshold_visibility,
        )
        self.image_edge_threshold_frame1 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Image Canny Threshold 1:",
            self.image_edge_threshold1,
            is_int=True,
            row=10,
        )
        self.image_edge_threshold_frame2 = self.create_threshold_frame(
            self.edge_contents_frame,
            "Image Canny Threshold 2:",
            self.image_edge_threshold2,
            is_int=True,
            row=11,
        )

        self._create_button(
            self.edge_contents_frame,
            "Calculate Ideal Thresholds",
            self.calculate_ideal_thresholds,
            row=12,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        edge_dilation_frame = ttk.Frame(self.edge_contents_frame)
        edge_dilation_frame.grid(
            row=13, column=0, columnspan=2, pady=ELEMENT_PADDING_Y, sticky="ew"
        )
        self._create_label(
            edge_dilation_frame,
            "Edge Dilation Kernel Size:",
            row=0,
            column=0,
            sticky="w",
        )
        self._create_entry(
            edge_dilation_frame,
            self.edge_dilation_kernel_size,
            row=0,
            column=1,
            width=5,
            sticky="w",
        )

        # Outline processing parameters
        self.outline_param_widgets = {}
        self._create_outline_parameter_row(
            self.edge_contents_frame,
            "enable_antialiasing",
            "Enable AA:",
            self.enable_antialiasing,
            row_num=14,
        )
        self._create_outline_parameter_row(
            self.edge_contents_frame,
            "min_contour_area",
            "Min Contour Area:",
            self.min_contour_area,
            row_num=15,
        )
        self._create_outline_parameter_row(
            self.edge_contents_frame,
            "strong_aa",
            "Strong AA:",
            self.strong_aa,
            row_num=16,
        )
        self._create_outline_parameter_row(
            self.edge_contents_frame, "weak_aa", "Weak AA:", self.weak_aa, row_num=17
        )

        # Outline color options
        self.outline_color_frame = ttk.Frame(self.edge_contents_frame)
        self.outline_color_frame.grid(
            row=18,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        self._create_label(
            self.outline_color_frame, "Outline Color Mode:", row=0, column=0, sticky="w"
        )
        self._create_combobox(
            self.outline_color_frame,
            self.outline_color_mode,
            [mode.value for mode in OutlineColorMode],
            row=0,
            column=1,
            bind_event=("<<ComboboxSelected>>", self.update_outline_color_visibility),
        )

        self.single_color_frame = ttk.Frame(self.outline_color_frame)
        self.single_color_frame.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        self.outline_color_label = self._create_label(
            self.single_color_frame, "Outline Color:", row=0, column=0, sticky="w"
        )
        self.outline_color_entry = self._create_entry(
            self.single_color_frame,
            self.outline_color,
            row=0,
            column=1,
            width=COLOR_ENTRY_WIDTH,
            sticky="w",
        )
        self._create_button(
            self.single_color_frame,
            "Pick",
            self.pick_outline_color,
            row=0,
            column=2,
            sticky="w",
        )

        self.dynamic_color_frame = ttk.Frame(self.outline_color_frame)
        self.dynamic_color_frame.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        self._create_label(
            self.dynamic_color_frame, "Object Color Mode:", row=0, column=0, sticky="w"
        )
        self._create_combobox(
            self.dynamic_color_frame,
            self.object_color_mode,
            [mode.value for mode in ObjectColorMode],
            row=0,
            column=1,
        )

        self._create_labeled_scale_with_entry(
            self.dynamic_color_frame, # Parent is the dynamic_color_frame
            "Outline Color Multiplier:",
            self.outline_color_multiplier,
            row=1, # Row within dynamic_color_frame
            column=0, # Use column 0 within dynamic_color_frame
            from_=0.0,
            to=2.0,
            label_width=LABEL_WIDTH # Use standard width or adjust
        )

        self.update_outline_color_visibility()

    def update_outline_color_visibility(self, event=None):
        """Changes outline color picker visibility based on color mode."""
        if self.outline_color_mode.get() == OutlineColorMode.SINGLE_COLOR.value:
            self.single_color_frame.grid()
            self.dynamic_color_frame.grid_remove()
        else:
            self.single_color_frame.grid_remove()
            self.dynamic_color_frame.grid()

    def pick_outline_color(self):
        """Opens color picker for outline color."""
        color = colorchooser.askcolor(
            title="Choose Outline Color", color=self.outline_color.get()
        )[1]
        if color:
            self.outline_color.set(color)

    def _create_shadow_options_section(self, parent_frame):
        """Creates shadow options widgets."""
        self._create_checkbutton(
            parent_frame,
            "Use Shadows",
            self.use_shadows,
            row=0,
            column=0,
            sticky="w",
            command=self.update_shadow_visibility,
        )

        # --- Frame to hold the options that appear when 'Use Shadows' is checked ---
        self.shadow_options_content_frame = ttk.Frame(parent_frame)
        self.shadow_options_content_frame.grid(
            row=1, column=0, columnspan=2, sticky='ew'
        )
        self.shadow_options_content_frame.grid_remove() # Start hidden

        # Shadow Method Dropdown
        method_frame = ttk.Frame(self.shadow_options_content_frame)
        method_frame.grid(row=0, column=0, columnspan=2, sticky='ew')
        self._create_label(method_frame, "Shadow Method:", row=0, column=0, sticky="w", width=LABEL_WIDTH)
        self.shadow_method_dropdown = self._create_combobox(
            method_frame,
            self.shadow_method,
            [m.value for m in ShadowMethod],
            row=0,
            column=1,
            bind_event=("<<ComboboxSelected>>", self.update_shadow_visibility),
        )

        # Shadow Intensity Slider+Entry
        self._create_labeled_scale_with_entry(
            self.shadow_options_content_frame,
            "Shadow Intensity:",
            self.shadow_intensity,
            row=1, # Next row in content frame
            column=0,
            from_=0.0,
            to=1.0,
            label_width=LABEL_WIDTH
        )

        # Shadow Threshold Slider+Entry
        self._create_labeled_scale_with_entry(
            self.shadow_options_content_frame,
            "Shadow Threshold:",
            self.shadow_threshold,
            row=2, # Next row in content frame
            column=0,
            from_=0.0,
            to=1.0,
            label_width=LABEL_WIDTH
        )

        # Shadow Color Picker Frame
        self.shadow_color_frame = ttk.Frame(self.shadow_options_content_frame)
        self.shadow_color_frame.grid(
            row=3, # Next row in content frame
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )
        self.shadow_color_label = self._create_label(
            self.shadow_color_frame, "Shadow Color:", row=0, column=0, sticky="w", width=LABEL_WIDTH
        )
        self.shadow_color_entry = self._create_entry(
            self.shadow_color_frame,
            self.shadow_color,
            row=0,
            column=1,
            width=COLOR_ENTRY_WIDTH,
            sticky="w",
        )
        self._create_button(
            self.shadow_color_frame,
            "Pick",
            self.pick_shadow_color,
            row=0,
            column=2,
            sticky="w",
        )

        # Initial visibility update call
        self.update_shadow_visibility() # Make sure relevant parts are shown/hidden initially

    def _create_specular_effects_section(self, parent_frame):
        """Creates specular effects options widgets."""
        self._create_checkbutton(
            parent_frame,
            "Use Stylized Specular",
            self.use_stylized_specular,
            row=0,
            column=0,
            sticky="w",
            command=self.update_specular_visibility,
        )

        # Desaturation Factor Slider+Entry
        self._create_labeled_scale_with_entry(
            parent_frame,
            "Desaturation Factor:",
            self.desaturation_factor,
            row=1, # Next row in parent_frame
            column=0,
            from_=0.0,
            to=1.0,
            label_width=LABEL_WIDTH
        )

        # Frame for the options specific to stylized specular
        # Keep self.specular_options_frame reference for hiding/showing
        specular_options_frame = self.specular_options_frame
        specular_options_frame.grid(
            row=2, # Next row in parent_frame
            column=0,
            columnspan=2,
            sticky="ew",
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
        )

        # Min/Max Area and Shape remain the same (Entries and Combobox)
        # ... (code for min_area, max_area, shape combobox) ...
        self._create_label(
            specular_options_frame, "Min Area:", row=0, column=0, sticky="w", width=LABEL_WIDTH
        )
        self._create_entry(
            specular_options_frame, self.min_specular_area, row=0, column=1, width=5, sticky="w"
        )
        self._create_label(
            specular_options_frame, "Max Area:", row=1, column=0, sticky="w", width=LABEL_WIDTH
        )
        self._create_entry(
            specular_options_frame, self.max_specular_area, row=1, column=1, width=5, sticky="w"
        )
        self._create_label(
            specular_options_frame, "Shape:", row=2, column=0, sticky="w", width=LABEL_WIDTH
        )
        self._create_combobox(
            specular_options_frame,
            self.specular_shape,
            ["circle", "square", "diamond", "plus"],
            row=2, column=1, sticky="w" # Ensure sticky is 'w' or 'ew'
        )


        # Replace scales with new helper
        self._create_labeled_scale_with_entry(
            specular_options_frame, "Falloff:", self.specular_falloff, row=3, column=0, from_=0.0, to=1.0, label_width=LABEL_WIDTH
        )
        self._create_labeled_scale_with_entry(
            specular_options_frame, "Size Multiplier:", self.specular_size_multiplier, row=4, column=0, from_=0.1, to=3.0, label_width=LABEL_WIDTH
        )

        # Expansion (Entry) remains the same
        exp_frame = ttk.Frame(specular_options_frame)
        exp_frame.grid(row=5, column=0, columnspan=2, sticky='ew')
        self._create_label(exp_frame, "Expansion:", row=0, column=0, sticky="w", width=LABEL_WIDTH)
        self._create_entry(exp_frame, self.specular_expansion, row=0, column=1, width=5, sticky="w")

        # Threshold (Entry) remains the same
        self._create_labeled_scale_with_entry(
            specular_options_frame, 
            "Threshold:", 
            self.specular_threshold, 
            row=6, 
            column=0, 
            from_=0, 
            to=255, 
            label_width=LABEL_WIDTH
        )
        
        # Tint Color Picker remains the same
        tint_color_frame = ttk.Frame(specular_options_frame)
        tint_color_frame.grid(row=7, column=0, columnspan=2, sticky='ew')
        self._create_label(tint_color_frame, "Tint Color:", row=0, column=0, sticky="w", width=LABEL_WIDTH)
        self.specular_tint_color_entry = self._create_entry(
            tint_color_frame, self.specular_tint_color, row=0, column=1, width=COLOR_ENTRY_WIDTH, sticky="w"
        )
        self._create_button(tint_color_frame, "Pick", self.pick_specular_tint_color, row=0, column=2, sticky="w")


        # Replace scales with new helper
        self._create_labeled_scale_with_entry(
            specular_options_frame, "Tint Strength:", self.specular_tint_strength, row=8, column=0, from_=0.0, to=1.0, label_width=LABEL_WIDTH
        )
        self._create_labeled_scale_with_entry(
            specular_options_frame, "Intensity:", self.specular_intensity_multiplier, row=9, column=0, from_=0.0, to=2.0, label_width=LABEL_WIDTH
        )
        self._create_labeled_scale_with_entry(
            specular_options_frame, "Alpha:", self.specular_alpha, row=10, column=0, from_=0.0, to=1.0, label_width=LABEL_WIDTH
        )

        # Remove old columnconfigure call if any
        # Ensure the frame starts hidden
        specular_options_frame.grid_remove()
        # Call visibility update
        self.update_specular_visibility()

    def _create_dithering_parameters_section(self, parent_frame):
        """Creates dithering parameters widgets."""
        # Keep self.dithering_param_frame reference for hiding/showing
        self.dithering_param_frame = parent_frame # Assign parent to the instance variable

        # Serpentine Checkbox Frame (keep as is)
        self.serpentine_frame = ttk.Frame(self.dithering_param_frame)
        self.serpentine_frame.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_checkbutton(
            self.serpentine_frame,
            "Serpentine (Floyd-Steinberg)",
            self.dithering_serpentine,
            row=0, column=0, sticky="w"
        )

        # Ordered Noise Slider+Entry Frame
        self.ordered_noise_frame = self._create_labeled_scale_with_entry(
            self.dithering_param_frame,
            "Ordered Noise Factor:",
            self.dithering_ordered_noise_factor,
            row=1, # Next row
            column=0,
            from_=0.0,
            to=1.0,
            label_width=LABEL_WIDTH
        )

        # Ordered Bayer Level Entry Frame (keep as is)
        self.ordered_bayer_frame = ttk.Frame(self.dithering_param_frame)
        self.ordered_bayer_frame.grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=ELEMENT_PADDING_X, pady=ELEMENT_PADDING_Y
        )
        self._create_label(
            self.ordered_bayer_frame, "Ordered Bayer Level:", row=0, column=0, sticky="w", width=LABEL_WIDTH
        )
        self._create_entry(
            self.ordered_bayer_frame, self.dithering_ordered_bayer_level, row=0, column=1, width=5, sticky="w"
        )

        # Random Noise Slider+Entry Frame
        self.random_noise_frame = self._create_labeled_scale_with_entry(
            self.dithering_param_frame,
            "Random Noise Factor:",
            self.dithering_random_noise_factor,
            row=3, # Next row
            column=0,
            from_=0.0,
            to=1.0,
            label_width=LABEL_WIDTH
        )

        # Ensure the main dithering frame starts hidden
        self.dithering_param_frame.grid_remove()
        # Call visibility update from the main method selection update
        # self.update_parameter_visibility() will handle showing/hiding this frame

    def _create_filters_section(self, parent_frame):
        """Creates filter selection widgets."""
        self.filter_listbox = tk.Listbox(
            parent_frame, selectmode=tk.SINGLE, exportselection=False
        )
        self.filter_listbox.grid(
            row=0, column=0, rowspan=4, padx=ELEMENT_PADDING_X, sticky="ns"
        )
        self.filter_listbox.bind(
            "<<ListboxSelect>>", self.update_filter_parameter_visibility
        )

        # Filter buttons
        button_frame = ttk.Frame(parent_frame)
        button_frame.grid(
            row=0, column=1, rowspan=4, padx=ELEMENT_PADDING_X, sticky="n"
        )

        self.add_filter_button = self._create_combobox(
            button_frame,
            StringVar(),
            [f.value for f in FilterType if f != FilterType.NONE],
            row=0,
            column=0,
            state="readonly",
        )
        self._create_button(
            button_frame, "Add", self.add_filter, row=1, column=0, sticky="ew"
        )
        self._create_button(
            button_frame,
            "Remove Filter",
            self.remove_filter,
            row=2,
            column=0,
            sticky="ew",
        )
        self._create_button(
            button_frame, "Move Up", self.move_filter_up, row=3, column=0, sticky="ew"
        )
        self._create_button(
            button_frame,
            "Move Down",
            self.move_filter_down,
            row=4,
            column=0,
            sticky="ew",
        )

        self.filter_param_frames = {}

        # Contrast parameters
        contrast_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.CONTRAST.value] = contrast_frame
        self._create_labeled_scale_with_entry(
            contrast_frame,
            "Alpha (Contrast):",
            self.contrast_alpha,
            row=0,
            column=0,
            from_=0.0,
            to=3.0,
            label_width=LABEL_WIDTH
        )
        self._create_labeled_scale_with_entry(
            contrast_frame,
            "Beta (Brightness):",
            self.contrast_beta,
            row=1,
            column=0,
            from_=-100,
            to=100,
            label_width=LABEL_WIDTH
        )

        # Sharpening parameters
        sharpen_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.SHARPEN.value] = sharpen_frame
        self._create_label(sharpen_frame, "Strength:", row=0, column=0, sticky="w")
        self._create_entry(
            sharpen_frame, self.sharpen_strength, row=0, column=1, width=5, sticky="w"
        )

        # Saturation parameters
        saturation_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.SATURATION.value] = saturation_frame
        self._create_label(saturation_frame, "Factor:", row=0, column=0, sticky="w")
        self._create_entry(
            saturation_frame,
            self.saturation_factor,
            row=0,
            column=1,
            width=5,
            sticky="w",
        )

        # Unsharp mask parameters
        unsharp_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.UNSHARP_MASK.value] = unsharp_frame
        self._create_label(unsharp_frame, "Sigma:", row=0, column=0, sticky="w")
        self._create_entry(
            unsharp_frame, self.unsharp_mask_sigma, row=0, column=1, width=5, sticky="w"
        )
        self._create_label(unsharp_frame, "Strength:", row=1, column=0, sticky="w")
        self._create_entry(
            unsharp_frame,
            self.unsharp_mask_strength,
            row=1,
            column=1,
            width=5,
            sticky="w",
        )

        # Posterize parameters
        posterize_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.POSTERIZE.value] = posterize_frame
        self._create_label(posterize_frame, "Levels:", row=0, column=0, sticky="w")
        self._create_entry(
            posterize_frame, self.posterize_levels, row=0, column=1, width=5, sticky="w"
        )

        # Vibrance parameters
        vibrance_frame = ttk.Frame(parent_frame)
        self.filter_param_frames[FilterType.VIBRANCE.value] = vibrance_frame
        self._create_label(vibrance_frame, "Strength", row=0, column=0, sticky="w")
        self._create_entry(
            vibrance_frame, self.vibrance_strength, row=0, column=1, width=5, sticky="w"
        )

    def _create_status_log_section(self, parent_frame):
        """Creates status log area."""
        self.status_log = scrolledtext.ScrolledText(
            parent_frame, state="disabled", height=10
        )
        self.status_log.grid(
            row=0,
            column=0,
            padx=ELEMENT_PADDING_X,
            pady=ELEMENT_PADDING_Y,
            sticky="nsew",
        )
        parent_frame.columnconfigure(0, weight=1)
        parent_frame.rowconfigure(0, weight=1)

    def _create_run_save_buttons(self):
        """Creates buttons for running and saving."""
        button_frame = ttk.Frame(self)
        button_frame.grid(row=1, column=0, sticky="ew", padx=WINDOW_PADDING, pady=20)

        self.run_button = self._create_button(
            button_frame,
            "Run Processing",
            self.run_processing,
            row=0,
            column=0,
            sticky="ew",
        )
        self.save_button = self._create_button(
            button_frame, "Save Image", self.save_image, row=0, column=1, sticky="ew"
        )
        self.save_button.config(state=tk.DISABLED)

        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

    def _create_palette_display_section(self, parent_frame):
        """Creates palette display area."""
        self.palette_label = tk.Label(parent_frame)
        self.palette_label.grid(row=0, column=0)

    def _configure_grid_weights(self):
        """Configures row and column weights for resizing."""
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

        # TODO: Keep this updated
        for i in range(14):
            self.scrollable_frame.grid_rowconfigure(i, weight=0)
        self.scrollable_frame.grid_columnconfigure(0, weight=1)

    def _initialize_ui_state(self):
        """Sets initial visibility and UI states."""
        self.update_parameter_visibility()
        self.update_edge_options_visibility()
        self.update_filter_parameter_visibility()
        self.update_initial_processing_visibility()
        self.update_shadow_visibility()

    def on_canvas_configure(self, event):
        """Handle canvas resize events."""
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        """Handles scrolling on the canvas."""
        self.canvas.yview_scroll(-1 * int(event.delta / 120), "units")

    def toggle_widget_visibility(self, widget, visible: bool):
        """Helper function to show/hide widgets."""
        if visible:
            widget.grid()
        else:
            widget.grid_remove()

    def update_edge_options_visibility(self):
        """Shows/hides the edge outlining options frame based on the checkbox."""
        self.toggle_widget_visibility(
            self.edge_contents_frame, self.use_edge_outlining.get()
        )

    def update_shadow_visibility(self, event=None):
        """Updates visibility of shadow options based on shadow usage and method."""
        use_shadows = self.use_shadows.get()
        self.toggle_widget_visibility(self.shadow_options_content_frame, use_shadows)

        if use_shadows:
            # Method specific label update (already inside the frame)
            selected_method = self.shadow_method.get()
            if selected_method == ShadowMethod.COLOR_REPLACE.value:
                self.shadow_color_label.config(text="Shadow Color:")
            elif selected_method == ShadowMethod.TINTED_DARKEN.value:
                self.shadow_color_label.config(text="Shadow Tint:")

    def update_specular_visibility(self):
        """Shows/hides specular options frame based on the checkbox."""
        self.toggle_widget_visibility(
            self.specular_options_frame, self.use_stylized_specular.get()
        )

    def pick_shadow_color(self):
        """Opens color picker for shadow color."""
        color = colorchooser.askcolor(
            title="Choose Color", color=self.shadow_color.get()
        )[1]
        if color:
            self.shadow_color.set(color)

    def pick_specular_tint_color(self):
        """Opens a color picker for the specular tint color."""
        color = colorchooser.askcolor(
            title="Choose Specular Tint Color", color=self.specular_tint_color.get()
        )[1]
        if color:
            self.specular_tint_color.set(color)

    def update_edge_threshold_visibility(self):
        """Shows/hides threshold controls based on the checkboxes."""
        self.toggle_widget_visibility(
            self.depth_edge_threshold_frame1, self.use_depth_edges.get()
        )
        self.toggle_widget_visibility(
            self.depth_edge_threshold_frame2, self.use_depth_edges.get()
        )
        self.toggle_widget_visibility(
            self.normal_edge_threshold_frame, self.use_normal_edges.get()
        )
        self.toggle_widget_visibility(
            self.image_edge_threshold_frame1, self.use_image_edges.get()
        )
        self.toggle_widget_visibility(
            self.image_edge_threshold_frame2, self.use_image_edges.get()
        )
        self.toggle_widget_visibility(
            self.shadow_edge_threshold_frame1, self.use_shadow_edges.get()
        )
        self.toggle_widget_visibility(
            self.shadow_edge_threshold_frame2, self.use_shadow_edges.get()
        )

    def calculate_ideal_thresholds(self):
        """Calculates and sets 'ideal' edge detection thresholds."""
        if self.use_image_edges.get() and self.original_image_path.get():
            try:
                img = load_image(self.original_image_path.get())
                thresh1, thresh2 = auto_canny_thresholds(
                    cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                )
                self.image_edge_threshold1.set(thresh1)
                self.image_edge_threshold2.set(thresh2)
            except Exception as e:
                messagebox.showerror(
                    "Error", f"Error calculating image thresholds: {e}"
                )

        if self.use_depth_edges.get() and self.depth_map_path.get():
            try:
                depth_map = load_image(self.depth_map_path.get(), grayscale=True)
                if depth_map is not None:
                    thresh1, thresh2 = auto_canny_thresholds(depth_map)
                    self.depth_edge_threshold1.set(thresh1)
                    self.depth_edge_threshold2.set(thresh2)
            except Exception as e:
                messagebox.showerror(
                    "Error", f"Error calculating depth thresholds: {e}"
                )

        if self.use_shadow_edges.get() and self.shadow_map_path.get():
            try:
                shadow_map = load_image(self.shadow_map_path.get(), grayscale=True)
                if shadow_map is not None:
                    thresh1, thresh2 = auto_canny_thresholds(shadow_map)
                    self.shadow_edge_threshold1.set(thresh1)
                    self.shadow_edge_threshold2.set(thresh2)
            except Exception as e:
                messagebox.showerror(
                    "Error", f"Error calculating shadow thresholds: {e}"
                )

        if self.use_normal_edges.get() and self.normal_map_path.get():
            try:
                normal_map = load_image(self.normal_map_path.get())
                if normal_map is not None:
                    threshold = auto_normal_threshold(normal_map)
                    self.normal_edge_threshold.set(round(threshold, 2))
            except Exception as e:
                messagebox.showerror(
                    "Error", f"Error calculating normal threshold: {e}"
                )

    def update_initial_processing_visibility(self, event=None):
        """Updates visibility of initial processing options based on input maps provided."""
        # Denoising widgets
        show_denoising = bool(
            self.diffuse_input_path.get()
            or self.specular_input_path.get()
            or self.transmission_input_path.get()
        )
        self.toggle_widget_visibility(self.denoising_frame, show_denoising)
        if show_denoising:
            self.toggle_widget_visibility(
                self.denoising_params_frame, self.use_denoising.get()
            )

        # Bilateral filtering widgets
        show_image = bool(
            self.diffuse_input_path.get()
            or self.specular_input_path.get()
            or self.transmission_input_path.get()
        )
        self.toggle_widget_visibility(self.image_bilateral_frame, show_image)
        if show_image:
            self.toggle_widget_visibility(
                self.image_bilateral_params_frame, self.use_image_bilateral_filter.get()
            )

        show_depth = bool(self.depth_map_path.get())
        self.toggle_widget_visibility(self.depth_bilateral_frame, show_depth)
        if show_depth:
            self.toggle_widget_visibility(
                self.depth_bilateral_params_frame, self.use_depth_bilateral_filter.get()
            )

        show_saliency = bool(self.saliency_map_path.get())
        self.toggle_widget_visibility(self.saliency_bilateral_frame, show_saliency)
        if show_saliency:
            self.toggle_widget_visibility(
                self.saliency_bilateral_params_frame,
                self.use_saliency_bilateral_filter.get(),
            )

    def update_filter_parameter_visibility(self, event=None):
        """Shows/hides filter parameter inputs based on the filter selected."""
        selected_indices = self.filter_listbox.curselection()
        if selected_indices:
            selected_filter = self.filter_listbox.get(selected_indices[0])
            self.current_filter.set(selected_filter)
        else:
            self.current_filter.set("")

        for filter_type, frame in self.filter_param_frames.items():
            if filter_type == self.current_filter.get():
                frame.grid(
                    row=0,
                    column=2,
                    columnspan=2,
                    sticky="ew",
                    padx=ELEMENT_PADDING_X,
                    pady=ELEMENT_PADDING_Y,
                )
            else:
                frame.grid_remove()

    def add_filter(self):
        """Adds the selected filter from the dropdown to the listbox and the selected_filters list."""
        selected_filter = self.add_filter_button.get()
        if selected_filter and selected_filter not in self.selected_filters:
            self.selected_filters.append(selected_filter)
            self.filter_listbox.insert(tk.END, selected_filter)
        self.add_filter_button.set("")
        logger.info(f"Selected filters: {self.selected_filters}")
        self.update_filter_parameter_visibility()

    def remove_filter(self):
        """Removes the selected filter from the listbox and selected_filters."""
        selected_indices = self.filter_listbox.curselection()
        if not selected_indices:
            return
        selected_index = selected_indices[0]
        selected_filter = self.filter_listbox.get(selected_index)

        if selected_filter in self.selected_filters:
            self.selected_filters.remove(selected_filter)
            self.filter_listbox.delete(selected_index)
        logger.info(f"Selected filters: {self.selected_filters}")
        self.update_filter_parameter_visibility()

    def move_filter_up(self):
        """Moves the selected filter up in the listbox and selected_filters."""
        selected_indices = self.filter_listbox.curselection()
        if not selected_indices or selected_indices[0] == 0:
            return
        selected_index = selected_indices[0]

        # Move in the internal list
        selected_filter = self.filter_listbox.get(selected_index)
        current_index = self.selected_filters.index(selected_filter)
        (
            self.selected_filters[current_index],
            self.selected_filters[current_index - 1],
        ) = (
            self.selected_filters[current_index - 1],
            self.selected_filters[current_index],
        )

        # Move in the listbox
        item = self.filter_listbox.get(selected_index)
        self.filter_listbox.delete(selected_index)
        self.filter_listbox.insert(selected_index - 1, item)
        self.filter_listbox.selection_clear(0, tk.END)
        self.filter_listbox.selection_set(selected_index - 1)
        logger.info(f"Selected filters: {self.selected_filters}")
        self.update_filter_parameter_visibility()

    def move_filter_down(self):
        """Moves the selected filter down in the listbox and selected_filters."""
        selected_indices = self.filter_listbox.curselection()
        if (
            not selected_indices
            or selected_indices[0] == self.filter_listbox.size() - 1
        ):
            return
        selected_index = selected_indices[0]

        # Move in the internal list
        selected_filter = self.filter_listbox.get(selected_index)
        current_index = self.selected_filters.index(selected_filter)
        (
            self.selected_filters[current_index],
            self.selected_filters[current_index + 1],
        ) = (
            self.selected_filters[current_index + 1],
            self.selected_filters[current_index],
        )

        # Move in the listbox
        item = self.filter_listbox.get(selected_index)
        self.filter_listbox.delete(selected_index)
        self.filter_listbox.insert(selected_index + 1, item)
        self.filter_listbox.selection_clear(0, tk.END)
        self.filter_listbox.selection_set(selected_index + 1)
        logger.info(f"Selected filters: {self.selected_filters}")
        self.update_filter_parameter_visibility()

    def generate_saliency_map(self):
        """Generates a saliency map, saves it, and automatically sets the path."""
        if not self.original_image_path.get():
            messagebox.showerror("Error", "Select an input image first.")
            return

        try:
            img = cv2.imread(self.original_image_path.get())
            if img is None:
                raise ValueError(
                    f"Failed to load image from {self.original_image_path.get()}"
                )

            saliency_map = generate_saliency_map(img)

            input_dir = os.path.dirname(self.original_image_path.get())
            input_filename = os.path.basename(self.original_image_path.get())
            name, ext = os.path.splitext(input_filename)
            saliency_map_path = os.path.join(input_dir, f"{name}_saliency_map.png")

            cv2.imwrite(saliency_map_path, saliency_map)
            self.saliency_map_path.set(saliency_map_path)
            logger.info(f"Saliency map generated and saved to: {saliency_map_path}")

        except Exception as e:
            logger.exception("Error generating saliency map:")
            messagebox.showerror("Error", f"Failed to generate saliency map: {e}")

    def _generate_default_segment_weights(self, num_segments: int) -> List[float]:
        """Generates default segment weights increasing linearly from 1/n to 1.0."""
        if num_segments <= 0:
            return []
        # Example: n=5 -> [1/5, 2/5, 3/5, 4/5, 5/5] -> [0.2, 0.4, 0.6, 0.8, 1.0]
        return [(i + 1) / num_segments for i in range(num_segments)]

    def create_sliders(
        self, parent_frame, num_sliders: int, slider_dict: Dict, label_prefix: str
    ):
        """Creates sliders with entries for segment weights."""
        # Clear previous sliders/entries first
        for widget in parent_frame.winfo_children():
             # Only destroy the frames created by _create_labeled_scale_with_entry
             # Assume other widgets (like buttons, parameter rows) should persist
            if isinstance(widget, ttk.Frame) and any(isinstance(c, ttk.Scale) for c in widget.winfo_children()):
                 widget.destroy()
        slider_dict.clear() # Clear the reference dictionary

        # Get the correct weight list
        if label_prefix.startswith("Depth"):
            segment_weights = self.depth_segment_weights
        elif label_prefix.startswith("Saliency"):
            segment_weights = self.saliency_segment_weights
        else:
            segment_weights = [] # Should not happen

        # Ensure weights list matches num_sliders
        if len(segment_weights) != num_sliders:
            segment_weights = self._generate_default_segment_weights(num_sliders)
            if label_prefix.startswith("Depth"):
                self.depth_segment_weights = segment_weights
            elif label_prefix.startswith("Saliency"):
                self.saliency_segment_weights = segment_weights

        # Determine starting row index (assuming first 3 rows are parameters/button)
        start_row = 3

        for i in range(num_sliders):
            initial_weight = segment_weights[i] if i < len(segment_weights) else 0.5 # Default fallback
            var = tk.DoubleVar(value=initial_weight)

            # Create the labeled scale with entry
            # Note: Using i + start_row for the grid row
            slider_frame = self._create_labeled_scale_with_entry(
                parent_frame,
                f"{label_prefix} {i+1} W:", # Add W: for weight
                var,
                row=i + start_row, # Place below existing widgets
                column=0, # Use column 0
                from_=0.0,
                to=2.0, # Allow weights > 1
                label_width=LABEL_WIDTH # Use standard width
            )

            # Store the frame for later use if needed, key by index i
            slider_dict[i] = slider_frame

            # --- Binding Logic
            # Need to update the backing list when the variable changes
            def _update_weight_list(value_str, index=i, var_ref=var, map_type=label_prefix):
                current_val = None # Initialize
                try:
                    logger.info(f"Trace value: {value_str}")
                    logger.info(f"value_str is True: {bool(value_str)}")
                    current_val = float(value_str)

                except ValueError:
                    return
                except Exception as e:
                    logger.error(f"Error converting trace value: {e}")
                    return

                if map_type.startswith("Depth"):
                    if index < len(self.depth_segment_weights):
                        self.depth_segment_weights[index] = current_val if current_val is not None else self.depth_segment_weights[index] # Keep old if invalid
                        # logger.info(f"Depth weights updated: {self.depth_segment_weights}")
                elif map_type.startswith("Saliency"):
                     if index < len(self.saliency_segment_weights):
                        self.saliency_segment_weights[index] = current_val if current_val is not None else self.saliency_segment_weights[index] # Keep old if invalid
                        # logger.info(f"Saliency weights updated: {self.saliency_segment_weights}")


            # Add trace to the variable itself
            var.trace_add("write", lambda name, index_trace, mode, i=i, v=var, m=label_prefix: _update_weight_list(v.get(), i, v, m))
            
            # Add binding FOR HIGHLIGHTING
            # Bind click to the frame and its children (Scale, Entry, Label)
            def create_click_handler(frame_widget, current_index):
                def handler(event):
                    # Reset background for all frames in this group
                    for idx, frm in slider_dict.items():
                        # Check if frm is a valid widget before configuring
                        if frm and isinstance(frm, tk.Widget) and frm.winfo_exists():
                           try:
                               frm.config(style="") # Reset to default style
                               # Or reset specific background if needed: frm.config(bg="SystemButtonFace")
                           except tk.TclError: # Catch error if widget was destroyed
                               pass
                    # Highlight the clicked frame
                    if frame_widget and isinstance(frame_widget, tk.Widget) and frame_widget.winfo_exists():
                       try:
                           # Using styles for highlighting is generally better with ttk
                           style = ttk.Style()
                           style_name = f"Highlight.TFrame"
                           # Configure the style only if it doesn't exist
                           if style_name not in style.element_names():
                                style.configure(style_name, background="lightblue")
                           frame_widget.config(style=style_name)
                       except tk.TclError:
                           pass

                return handler

            click_handler = create_click_handler(slider_frame, i)
            slider_frame.bind("<Button-1>", click_handler)
            # Bind children as well for better click detection
            for child in slider_frame.winfo_children():
                child.bind("<Button-1>", click_handler)

    def update_num_segments_depth(self, *args):
        """Updates the number of depth sliders and segment_weights."""
        try:
            num_segments = max(1, min(self.depth_num_segments.get(), 32))
            self.depth_num_segments.set(num_segments)

            self.depth_segment_weights = self._generate_default_segment_weights(num_segments)
            logger.info(f"Depth weights reinitialized: {self.depth_segment_weights}")

            self.create_sliders(
                self.depth_param_frame,
                num_segments,
                self.depth_sliders,
                "Depth Segment",
            )
        except tk.TclError:
            pass

    def update_num_segments_saliency(self, *args):
        """Updates the number of saliency sliders and segment_weights."""
        try:
            num_segments = max(1, min(self.saliency_num_segments.get(), 32))
            self.saliency_num_segments.set(num_segments)

            self.saliency_segment_weights = self._generate_default_segment_weights(num_segments)
            logger.info(
                f"Saliency weights reinitialized: {self.saliency_segment_weights}"
            )

            self.create_sliders(
                self.saliency_param_frame,
                num_segments,
                self.saliency_sliders,
                "Saliency Segment",
            )
        except tk.TclError:
            pass

    def visualize_segment(self, map_type: str):
        """Visualizes the selected depth or saliency segment."""
        if not self.original_image_path.get():
            messagebox.showerror("Error", "Select an input image first.")
            return

        if map_type == "depth" and not self.depth_map_path.get():
            messagebox.showerror("Error", "Select a depth map first.")
            return
        elif map_type == "saliency" and not self.saliency_map_path.get():
            messagebox.showerror("Error", "Select a saliency map first.")
            return

        if map_type == "depth":
            sliders_frames_dict = self.depth_sliders
            num_segments = self.depth_num_segments.get()
            map_path = self.depth_map_path.get()
            smoothing_sigma = self.depth_smoothing_sigma.get()
            filter_params = self.depth_filter_params
            use_bilateral_filter = self.use_depth_bilateral_filter.get()
        elif map_type == "saliency":
            sliders_frames_dict = self.saliency_sliders
            num_segments = self.saliency_num_segments.get()
            map_path = self.saliency_map_path.get()
            smoothing_sigma = self.saliency_smoothing_sigma.get()
            filter_params = self.saliency_filter_params
            use_bilateral_filter = self.use_saliency_bilateral_filter.get()
        else:
            return

        # Find selected index by checking the style/background
        selected_index = None
        style = ttk.Style()
        highlight_style_name = "Highlight.TFrame" # Must match the style name used in create_sliders

        for index, frame_widget in sliders_frames_dict.items():
             # Check if widget exists and has the highlight style
            if (frame_widget and isinstance(frame_widget, tk.Widget) and
                frame_widget.winfo_exists()):
                try:
                    # Check the applied style
                    if frame_widget.cget("style") == highlight_style_name:
                         selected_index = index
                         break
                    # Fallback check for direct background color if styles aren't working reliably
                    # elif frame_widget.cget("background") == "lightblue":
                    #      selected_index = index
                    #      break
                except tk.TclError: # Widget might be destroyed
                    continue

        if selected_index is None:
            messagebox.showinfo(
                "Info",
                "Click on a segment slider/label/entry to select it, then click 'Visualize Segment'.",
            )
            return

        try:
            img = cv2.imread(self.original_image_path.get())
            input_map = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
            if img is None or input_map is None:
                raise ValueError("Failed to load image or map.")

            input_map = cv2.resize(
                input_map, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
            )
            if use_bilateral_filter:
                input_map = cv2.bilateralFilter(
                    input_map,
                    filter_params["d"].get(),
                    filter_params["sigmaColor"].get(),
                    filter_params["sigmaSpace"].get(),
                )

            # Use same normalization function as in quantization strategy
            use_quadratic = map_type == "depth"  # Apply quadratic transformation for depth maps
            input_map = normalize_input_map(input_map, quadratic=use_quadratic)
            
            # Apply Gaussian smoothing after normalization, same as in quantization
            input_map = ndimage.gaussian_filter(input_map, sigma=smoothing_sigma)

            thresholds = np.linspace(0, 1, num_segments + 1)
            lower_bound = thresholds[selected_index]
            upper_bound = thresholds[selected_index + 1]
            mask = (input_map >= lower_bound) & (input_map <= upper_bound)

            visualization = np.zeros_like(img)
            visualization[mask] = [0, 0, 255]

            visualization_pil = Image.fromarray(
                cv2.cvtColor(visualization, cv2.COLOR_BGR2RGB)
            )
            self.image_display_window.update_image(processed_image=visualization_pil)
            self.save_button.config(state=tk.NORMAL)

        except Exception as e:
            logger.exception("Error visualizing segment:")
            messagebox.showerror("Error", f"Failed to visualize segment: {e}")

    def update_parameter_visibility(self, event=None):
        """Show/hide parameters based on selected methods."""
        visibility_map = {
            "pixel_size": self.pixelization_method.get() != PixelizationMethod.NONE.value and 
                     self.pixelization_method.get() != PixelizationMethod.ADAPTIVE_GRID.value and
                     self.pixelization_method.get() != PixelizationMethod.SALIENCY_MAP.value,
            "antialias": self.pixelization_method.get()
            == PixelizationMethod.SIMPLE.value,
            "palette_size": self.quantization_method.get()
            not in [QuantizationMethod.NONE.value],
            "median_cut_quality": self.quantization_method.get()
            in [QuantizationMethod.MODIFIED_MEDIAN_CUT.value],
            "slic_segments": self.pixelization_method.get()
            in [PixelizationMethod.SLIC.value],
            "slic_compactness": self.pixelization_method.get()
            in [PixelizationMethod.SLIC.value],
            "adaptive_min_cell_size": self.pixelization_method.get()
            == PixelizationMethod.ADAPTIVE_GRID.value,
            "adaptive_max_cell_size": self.pixelization_method.get()
            == PixelizationMethod.ADAPTIVE_GRID.value,
            "adaptive_max_depth": self.pixelization_method.get()
            == PixelizationMethod.ADAPTIVE_GRID.value,
            "adaptive_variance_threshold": self.pixelization_method.get()
            == PixelizationMethod.ADAPTIVE_GRID.value,
            "saliency_map_params": self.pixelization_method.get()
            == PixelizationMethod.SALIENCY_MAP.value,
            "depth_params": self.quantization_method.get()
            == QuantizationMethod.DEPTH.value,
            "saliency_params": self.quantization_method.get()
            == QuantizationMethod.SALIENCY.value,
            "dithering_params": self.dithering_method.get()
            != DitheringMethod.NONE.value,
            "bilateral_params": self.quantization_method.get()
            in [QuantizationMethod.DEPTH.value, QuantizationMethod.SALIENCY.value],
        }

        def set_visibility(name, visible):
            if name in self.param_widgets:
                widget, _ = self.param_widgets.get(name, (None, None))
                if widget:
                    self.toggle_widget_visibility(widget, visible)

        for name, visible in visibility_map.items():
            if name not in [
                "depth_params",
                "saliency_params",
                "dithering_params",
                "bilateral_params",
            ]:
                set_visibility(name, visible)

        self.toggle_widget_visibility(
            self.depth_param_frame, visibility_map["depth_params"]
        )
        self.toggle_widget_visibility(
            self.saliency_param_frame, visibility_map["saliency_params"]
        )
        self.toggle_widget_visibility(
            self.dithering_param_frame, visibility_map["dithering_params"]
        )
        self.toggle_widget_visibility(
            self.saliency_map_param_frame, visibility_map["saliency_map_params"]
        )

        if visibility_map["dithering_params"]:
            dithering_method = self.dithering_method.get()
            self.toggle_widget_visibility(
                self.serpentine_frame, dithering_method == DitheringMethod.FLOYD.value
            )
            self.toggle_widget_visibility(
                self.ordered_noise_frame,
                dithering_method == DitheringMethod.ORDERED.value,
            )
            self.toggle_widget_visibility(
                self.ordered_bayer_frame,
                dithering_method == DitheringMethod.ORDERED.value,
            )
            self.toggle_widget_visibility(
                self.random_noise_frame,
                dithering_method == DitheringMethod.RANDOM.value,
            )
        else:
            self.toggle_widget_visibility(self.serpentine_frame, False)
            self.toggle_widget_visibility(self.ordered_noise_frame, False)
            self.toggle_widget_visibility(self.ordered_bayer_frame, False)
            self.toggle_widget_visibility(self.random_noise_frame, False)

    def browse_output_folder(self):
        """Opens the file browser to browse for output folder."""
        folderpath = filedialog.askdirectory()
        if folderpath:
            self.output_folder_path.set(folderpath)

    def browse_map(self, map_var: StringVar, label_text: str):
        """Opens the file browser to browse for map files."""
        filepath = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff")]
        )
        if filepath:
            map_var.set(filepath)
            if label_text == "Combined Input (Evaluation)":
                try:
                    img = Image.open(filepath)
                    self.image_display_window.update_image(original_image=img)
                except Exception as e:
                    logger.error(f"Error loading image for display: {e}")
                    messagebox.showerror(
                        "Display Error", "Could not display the image."
                    )
            self.update_initial_processing_visibility()

    def edit_map(self, map_var: StringVar, map_type: str):
        """Opens the map in MS Paint for editing."""
        if not self.original_image_path.get():
            messagebox.showerror("Error", "Select an input image first.")
            return

        map_path = map_var.get()
        if not map_path:
            messagebox.showerror("Error", f"Select a {map_type} map first.")
            return

        try:
            map_img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
            if map_img is None:
                raise ValueError(f"Failed to load {map_type} map from {map_path}")

            temp_filename = os.path.join(
                os.path.dirname(map_path), f"temp_{map_type}_map.png"
            )
            cv2.imwrite(temp_filename, map_img)

            subprocess.run(["mspaint", temp_filename])

            edited_map = cv2.imread(temp_filename, cv2.IMREAD_GRAYSCALE)
            if edited_map is None:
                raise ValueError(
                    f"Failed to reload edited {map_type} map.  Did you save changes in Paint?"
                )

            cv2.imwrite(map_path, edited_map)
            logger.info(f"Edited {map_type} map saved to {map_path}")

        except Exception as e:
            logger.exception(f"Error editing {map_type} map:")
            messagebox.showerror("Error", f"Failed to edit {map_type} map: {e}")

    def open_image(self, image_path: str):
        """Opens the image in the default image viewer."""
        if not image_path:
            messagebox.showwarning("Warning", "No image selected.")
            return
        try:
            if os.path.exists(image_path):
                os.startfile(image_path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not open image: {e}")

    def _setup_logger(self):
        """Sets up logging to the status log."""
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        text_handler = TextHandler(self.status_log)
        logger.addHandler(text_handler)

    def run_processing(self):
        """Executes the pixel art generation process based on GUI parameters."""
        if not self.original_image_path.get():
            messagebox.showerror("Error", "Select an input image.")
            return
        if not self.output_folder_path.get():
            messagebox.showerror("Error", "Select an output folder.")
            return

        try:
            config = self._collect_processing_parameters()
            self.generator = PixelArtGenerator(config)

            (
                self.original_image,
                out_large_img,
                self.small_image,
                output_path,
                measures,
            ) = self.generator.process(
                **self._collect_image_paths()
            )

            self.processed_image = out_large_img

            original_image_pil = Image.fromarray(
                cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            )
            processed_image_pil = Image.fromarray(
                cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2RGB)
            )
            self.image_display_window.update_image(
                original_image_pil, processed_image_pil
            )
            self.save_button.config(state=tk.NORMAL)

            logger.info(f"Processing complete. Output saved to: {output_path}")
            logger.info(f"Measures: {measures}")

            final_palette = self.generator.get_palette()
            if final_palette is not None and len(final_palette) < 64:
                self.display_palette(final_palette)
            else:
                logger.warning("No palette to display or palette too large.")

        except Exception as e:
            logger.exception("An error occurred during processing:")
            messagebox.showerror("Error", f"An error occurred: {e}")

    def _collect_processing_parameters(self):
        """Collects all parameters from the GUI and returns a PixelArtConfig object."""
        config = PixelArtConfig(
            pixel_size=self.pixel_size.get(),
            output_folder=self.output_folder_path.get(),
            palette_file=self.palette_file_path.get() or None,
            use_custom_palette=self.use_custom_palette.get(),
            diffuse_strength=self.diffuse_strength.get(),
            specular_strength=self.specular_strength.get(),
            transmission_strength=self.transmission_strength.get(),
            volume_strength=self.volume_strength.get(),
            emission_strength=self.emission_strength.get(),
            environment_strength=self.environment_strength.get(),
            desaturation_factor=self.desaturation_factor.get(),
            denoising=DenoisingConfig(
                use_denoising=self.use_denoising.get(),
                denoising_strength=self.denoising_strength.get(),
                denoising_template_window_size=self.denoising_template_window_size.get(),
                denoising_search_window_size=self.denoising_search_window_size.get(),
            ),
            dithering=DitheringConfig(
                method=DitheringMethod(self.dithering_method.get()),
                serpentine=self.dithering_serpentine.get(),
                ordered_noise_factor=self.dithering_ordered_noise_factor.get(),
                ordered_bayer_level=self.dithering_ordered_bayer_level.get(),
                random_noise_factor=self.dithering_random_noise_factor.get(),
            ),
            quantization=self._create_quantizer_config(),
            pixelization=PixelizationConfig(
                method=PixelizationMethod(self.pixelization_method.get()),
                pixel_size=self.pixel_size.get(),
                antialias=self.antialias.get(),
                slic=SlicConfig(
                    segments=self.slic_segments.get(),
                    compactness=self.slic_compactness.get(),
                ),
                adaptive_grid=AdaptiveGridConfig(
                    min_cell_size=self.adaptive_min_cell_size.get(),
                    max_cell_size=self.adaptive_max_cell_size.get(),
                    max_depth=self.adaptive_max_depth.get(),
                    variance_threshold=self.adaptive_variance_threshold.get(),
                ),
                saliency_map=SaliencyMapConfig(
                    min_pixel_size=self.saliency_min_pixel_size.get(),
                    max_pixel_size=self.saliency_max_pixel_size.get(),
                    map_influence=self.saliency_map_influence.get(),
                    saliency_gamma=self.saliency_gamma.get(),
                ),
            ),
            specular=SpecularConfig(
                use_stylized_specular=self.use_stylized_specular.get(),
                min_specular_area=self.min_specular_area.get(),
                max_specular_area=self.max_specular_area.get(),
                specular_shape=self.specular_shape.get(),
                specular_falloff=self.specular_falloff.get(),
                specular_size_multiplier=self.specular_size_multiplier.get(),
                specular_expansion=self.specular_expansion.get(),
                specular_threshold=self.specular_threshold.get(),
                specular_tint_color=self._hex_to_rgb(self.specular_tint_color.get()),
                specular_tint_strength=self.specular_tint_strength.get(),
                specular_intensity_multiplier=self.specular_intensity_multiplier.get(),
                specular_alpha=self.specular_alpha.get(),
            ),
            edge=EdgeConfig(
                use_edges_outlines=self.use_edge_outlining.get(),
                use_depth_edges=self.use_depth_edges.get(),
                use_normal_edges=self.use_normal_edges.get(),
                use_object_edges=self.use_object_edges.get(),
                use_image_edges=self.use_image_edges.get(),
                use_shadow_edges=self.use_shadow_edges.get(),
                edge_dilation_kernel_size=self.edge_dilation_kernel_size.get(),
                depth_edge_threshold1=self.depth_edge_threshold1.get(),
                depth_edge_threshold2=self.depth_edge_threshold2.get(),
                shadow_edge_threshold1=self.shadow_edge_threshold1.get(),
                shadow_edge_threshold2=self.shadow_edge_threshold2.get(),
                normal_edge_threshold=self.normal_edge_threshold.get(),
                image_edge_threshold1=self.image_edge_threshold1.get(),
                image_edge_threshold2=self.image_edge_threshold2.get(),
                use_edge_skeletonization=self.use_edge_skeletonization.get(),
            ),
            outline=OutlineConfig(
                enable_antialiasing=self.enable_antialiasing.get(),
                min_contour_area=self.min_contour_area.get(),
                strong_aa=self.strong_aa.get(),
                weak_aa=self.weak_aa.get(),
                outline_color_mode=OutlineColorMode(self.outline_color_mode.get()),
                outline_color=self._hex_to_rgb(self.outline_color.get()),
                object_color_mode=ObjectColorMode(self.object_color_mode.get()),
                outline_color_multiplier=self.outline_color_multiplier.get(),
            ),
            shadow=ShadowConfig(
                use_shadows=self.use_shadows.get(),
                shadow_intensity=self.shadow_intensity.get(),
                shadow_threshold=self.shadow_threshold.get(),
                shadow_color=self._hex_to_rgb(self.shadow_color.get()),
                shadow_method=ShadowMethod(self.shadow_method.get()),
            ),
            bilateral_filter=BilateralFilterConfig(
                use_image_bilateral_filter=self.use_image_bilateral_filter.get(),
                use_depth_bilateral_filter=self.use_depth_bilateral_filter.get(),
                use_saliency_bilateral_filter=self.use_saliency_bilateral_filter.get(),
                image_d=self.image_filter_params["d"].get(),
                image_sigmaColor=self.image_filter_params["sigmaColor"].get(),
                image_sigmaSpace=self.image_filter_params["sigmaSpace"].get(),
                depth_d=self.depth_filter_params["d"].get(),
                depth_sigmaColor=self.depth_filter_params["sigmaColor"].get(),
                depth_sigmaSpace=self.depth_filter_params["sigmaSpace"].get(),
                saliency_d=self.saliency_filter_params["d"].get(),
                saliency_sigmaColor=self.saliency_filter_params["sigmaColor"].get(),
                saliency_sigmaSpace=self.saliency_filter_params["sigmaSpace"].get(),
            ),
            morphological=MorphologicalConfig(
                use_morphological_closing=self.use_morphological_closing.get(),
                closing_kernel_size=self.closing_kernel_size.get(),
            ),
            filter_config=FilterConfig(filters=self._collect_filters_config()),
        )
        return config

    def _collect_image_paths(self) -> dict:
        """Extracts process kwargs from PixelArtConfig object."""
        kwargs = {
            "original_image_path": self.original_image_path.get(),
            "diffuse_input_path": self.diffuse_input_path.get() or None,
            "specular_input_path": self.specular_input_path.get() or None,
            "transmission_input_path": self.transmission_input_path.get() or None,
            "volume_input_path": self.volume_input_path.get() or None,
            "emission_input_path": self.emission_input_path.get() or None,
            "environment_input_path": self.environment_input_path.get() or None,
            "shadow_map_path": self.shadow_map_path.get() or None,
            "depth_map_path": self.depth_map_path.get() or None,
            "normal_map_path": self.normal_map_path.get() or None,
            "object_map_path": self.object_map_path.get() or None,
            "saliency_map_path": self.saliency_map_path.get() or None,
        }
        return kwargs

    def _create_quantizer_config(self):
        """Creates QuantizationConfig based on selected quantization method and parameters."""
        quantization_method_str = self.quantization_method.get()
        quantization_method_enum = QuantizationMethod(quantization_method_str)
        palette_size = self.palette_size.get()

        if quantization_method_enum == QuantizationMethod.DEPTH:
            return QuantizationConfig(
                method=QuantizationMethod.DEPTH,
                palette_size=palette_size,
                num_segments=self.depth_num_segments.get(),
                smoothing_sigma=self.depth_smoothing_sigma.get(),
                depth_segment_weights=self.depth_segment_weights,
            )
        elif quantization_method_enum == QuantizationMethod.SALIENCY:
            return QuantizationConfig(
                method=QuantizationMethod.SALIENCY,
                palette_size=palette_size,
                num_segments=self.saliency_num_segments.get(),
                smoothing_sigma=self.saliency_smoothing_sigma.get(),
                saliency_segment_weights=self.saliency_segment_weights,
            )
        elif quantization_method_enum == QuantizationMethod.MODIFIED_MEDIAN_CUT:
            return QuantizationConfig(
                palette_size=palette_size,
                method=QuantizationMethod.MODIFIED_MEDIAN_CUT,
                quality=self.median_cut_quality.get(),
            )
        elif quantization_method_enum in [
            QuantizationMethod.MEDIAN_CUT,
            QuantizationMethod.POPULARITY,
            QuantizationMethod.KMEANS,
        ]:
            return QuantizationConfig(
                method=quantization_method_enum,
                palette_size=palette_size,
            )
        else:
            return QuantizationConfig(
                method=quantization_method_enum,
                palette_size=palette_size,
            )

    def _collect_filters_config(self):
        """Collects and configures filter objects based on GUI selections."""
        filters_config = []
        for filter_type_str in self.selected_filters:
            filter_type = FilterType(filter_type_str)
            if filter_type == FilterType.CONTRAST:
                filters_config.append(
                    ContrastFilterConfig(
                        alpha=self.contrast_alpha.get(), beta=self.contrast_beta.get()
                    )
                )
            elif filter_type == FilterType.SHARPEN:
                filters_config.append(
                    SharpenFilterConfig(strength=self.sharpen_strength.get())
                )
            elif filter_type == FilterType.SATURATION:
                filters_config.append(
                    SaturationFilterConfig(factor=self.saturation_factor.get())
                )
            elif filter_type == FilterType.UNSHARP_MASK:
                filters_config.append(
                    UnsharpMaskFilterConfig(
                        sigma=self.unsharp_mask_sigma.get(),
                        strength=self.unsharp_mask_strength.get(),
                    )
                )
            elif filter_type == FilterType.POSTERIZE:
                filters_config.append(
                    PosterizeFilterConfig(levels=self.posterize_levels.get())
                )
            elif filter_type == FilterType.VIBRANCE:
                filters_config.append(
                    VibranceFilterConfig(strength=self.vibrance_strength.get())
                )
        return filters_config

    def _get_min_pixel_size_for_pixelization(self):
        """Gets min pixel size for saliency pixelization."""
        if self.pixelization_method.get() == PixelizationMethod.SALIENCY.value:
            return self.saliency_min_pixel_size.get()
        return 0

    def _get_max_pixel_size_for_pixelization(self):
        """Gets max pixel size for saliency pixelization."""
        if self.pixelization_method.get() == PixelizationMethod.SALIENCY.value:
            return self.saliency_max_pixel_size.get()
        return 0

    def _get_segments_for_pixelization(self):
        """Gets segments parameter for SLIC pixelization methods."""
        if self.pixelization_method.get() in [
            PixelizationMethod.SLIC.value,
            PixelizationMethod.SLIC_GRID.value,
        ]:
            return self.slic_segments.get()
        return 100

    def _get_compactness_for_pixelization(self):
        """Gets compactness parameter for SLIC pixelization methods."""
        if self.pixelization_method.get() in [
            PixelizationMethod.SLIC.value,
            PixelizationMethod.SLIC_GRID.value,
        ]:
            return self.slic_compactness.get()
        return 10.0

    def _hex_to_rgb(self, hex_color):
        """Converts hex color string to RGB tuple."""
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))

    def save_image(self):
        """Saves the processed image."""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
            initialdir=self.output_folder_path.get(),
        )
        if file_path:
            try:
                cv2.imwrite(file_path, self.processed_image)
                messagebox.showinfo("Saved Successfully", f"Image saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {e}")

    def display_palette(self, palette: List[List[int]]):
        """Displays the color palette in the GUI."""
        if not palette:
            return

        for widget in self.palette_label.winfo_children():
            widget.destroy()

        canvas_width = len(palette) * 20
        canvas_height = 20
        canvas = tk.Canvas(self.palette_label, width=canvas_width, height=canvas_height)
        canvas.grid(row=0, column=0)

        x_offset = 0
        for color in palette:
            color_hex = "#{:02x}{:02x}{:02x}".format(color[2], color[1], color[0])
            canvas.create_rectangle(
                x_offset, 0, x_offset + 20, 20, fill=color_hex, outline=color_hex
            )
            x_offset += 20


if __name__ == "__main__":
    app = PixelArtGUI()
    app.mainloop()
