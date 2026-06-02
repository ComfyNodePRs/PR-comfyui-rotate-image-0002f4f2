"""
rotate-image — ComfyUI Custom Nodes
====================================

Provides two paired nodes for angle-based image rotation in ComfyUI pipelines:

  • RotateImage          — rotate by any angle, expand canvas, fill with black
  • RestoreRotatedImage  — reverse the rotation and crop to original dimensions

Typical workflow
----------------
  [Image] → RotateImage → [processing nodes] → RestoreRotatedImage → [Result]

The RotateImage node emits a ROTATION_INFO value that must be wired into
RestoreRotatedImage so it can perform the exact inverse transformation.
"""

from nodes.rotate_image import RotateImage
from nodes.restore_rotated import RestoreRotatedImage

# ---------------------------------------------------------------------------
# ComfyUI node registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "RotateImage": RotateImage,
    "RestoreRotatedImage": RestoreRotatedImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RotateImage": "Rotate Image",
    "RestoreRotatedImage": "Restore Rotated Image",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
