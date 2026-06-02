"""
RotateImage — ComfyUI custom node.

Rotates an IMAGE (and optional MASK) by a user-specified angle, expanding
the canvas and filling new areas with black.  Outputs the rotated image,
the rotated mask, and a ROTATION_INFO dict that the paired
RestoreRotatedImage node needs to reverse the transformation.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Constants — hardcoded so INPUT_TYPES() never depends on a dynamic import
# ---------------------------------------------------------------------------

_INTERPOLATION_CHOICES = ["NEAREST", "BILINEAR", "BICUBIC", "LANCZOS"]
_DEFAULT_INTERPOLATION = "BICUBIC"

# PIL resampling filters (PIL.Image.rotate only supports NEAREST/BILINEAR/BICUBIC;
# LANCZOS is silently promoted to BICUBIC for the rotation step)
_RESAMPLE_MAP = {
    "NEAREST":  Image.Resampling.NEAREST,
    "BILINEAR": Image.Resampling.BILINEAR,
    "BICUBIC":  Image.Resampling.BICUBIC,
    "LANCZOS":  Image.Resampling.BICUBIC,  # LANCZOS not supported by rotate()
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """(H, W, C) float32 [0,1] → PIL RGB"""
    arr = (t.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB → (H, W, C) float32 [0,1]"""
    return torch.from_numpy(
        np.array(img.convert("RGB")).astype(np.float32) / 255.0
    )


def _mask_to_pil(t: torch.Tensor) -> Image.Image:
    """(H, W) float32 [0,1] → PIL L"""
    arr = (t.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _pil_to_mask(img: Image.Image) -> torch.Tensor:
    """PIL L → (H, W) float32 [0,1]"""
    return torch.from_numpy(
        np.array(img.convert("L")).astype(np.float32) / 255.0
    )


# ---------------------------------------------------------------------------
# Node class
# ---------------------------------------------------------------------------

class RotateImage:
    """
    Rotate an image (and optional mask) by a given angle.

    The canvas is expanded so that no content is clipped; new areas are
    filled with black.  A ROTATION_INFO dict is emitted so that the
    RestoreRotatedImage node can exactly reverse the transformation.
    """

    CATEGORY = "image/transform"
    FUNCTION = "rotate"
    RETURN_TYPES = ("IMAGE", "MASK", "ROTATION_INFO")
    RETURN_NAMES = ("image", "mask", "rotation_info")

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — ComfyUI naming convention
        return {
            "required": {
                "image": ("IMAGE",),
                "angle": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -360.0,
                        "max": 360.0,
                        "step": 0.1,
                    },
                ),
                "interpolation": (
                    _INTERPOLATION_CHOICES,
                    {"default": _DEFAULT_INTERPOLATION},
                ),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def rotate(
        self,
        image: torch.Tensor,
        angle: float,
        interpolation: str,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Parameters
        ----------
        image:
            ComfyUI IMAGE tensor, shape (B, H, W, C), float32 in [0, 1].
        angle:
            Rotation angle in degrees.  Positive = counter-clockwise (PIL convention).
        interpolation:
            One of _INTERPOLATION_CHOICES.
        mask:
            Optional ComfyUI MASK tensor, shape (B, H, W), float32 in [0, 1].

        Returns
        -------
        (rotated_image, rotated_mask, rotation_info)
        """
        resample = _RESAMPLE_MAP.get(interpolation, _RESAMPLE_MAP[_DEFAULT_INTERPOLATION])

        # Original spatial dimensions (from the first image in the batch)
        _, orig_h, orig_w, _ = image.shape

        # --- Rotate images ---
        rotated_images = []
        for i in range(image.shape[0]):
            pil_img = _tensor_to_pil(image[i])
            rotated = pil_img.rotate(
                angle,
                resample=resample,
                expand=True,
                fillcolor=(0, 0, 0),
            )
            rotated_images.append(_pil_to_tensor(rotated))
        out_image = torch.stack(rotated_images, dim=0)

        # --- Rotate masks ---
        if mask is not None:
            rotated_masks = []
            for i in range(mask.shape[0]):
                pil_mask = _mask_to_pil(mask[i])
                rotated_m = pil_mask.rotate(
                    angle,
                    resample=resample,
                    expand=True,
                    fillcolor=0,
                )
                rotated_masks.append(_pil_to_mask(rotated_m))
            out_mask = torch.stack(rotated_masks, dim=0)
        else:
            _, rh, rw, _ = out_image.shape
            out_mask = torch.zeros((image.shape[0], rh, rw), dtype=torch.float32)

        rotation_info = {
            "angle": angle,
            "original_width": orig_w,
            "original_height": orig_h,
            "interpolation": interpolation,
        }

        return (out_image, out_mask, rotation_info)
