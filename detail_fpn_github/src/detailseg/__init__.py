"""Detail-FPN: full-resolution boundary compensation for CT segmentation."""

from .model import DetailConvNeXt, DetailFPNHead, SemanticFPNHead, build_model

__all__ = ["DetailConvNeXt", "DetailFPNHead", "SemanticFPNHead", "build_model"]
__version__ = "0.1.0"
