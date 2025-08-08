class Color:
    """
    Color class for representing RGB(A) colors. Used in octree quantization.
    """

    def __init__(self, red=0, green=0, blue=0, alpha=None):
        """
        Initialize color with red, green, blue, and optional alpha values.
        """
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha