"""aiclean - find and remove AI-detection artifacts in audio files."""

from .analyze import analyze, analyze_file
from .repair import repair, repair_file

__version__ = "0.1.0"
__all__ = ["analyze", "analyze_file", "repair", "repair_file", "__version__"]
