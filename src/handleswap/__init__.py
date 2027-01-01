"""handle-swap: replace a burned-in @handle in a video with a new name."""

__version__ = "1.0.0"

from .config import Settings, load_settings
from .pipeline import detect_regions, run_swap

__all__ = ["Settings", "load_settings", "detect_regions", "run_swap", "__version__"]
