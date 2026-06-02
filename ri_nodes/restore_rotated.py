"""
RestoreRotatedImage — ComfyUI custom node.

Reverses the rotation applied by RotateImage: rotates the processed image
back by the negative of the original angle, then centre-crops to the
original dimensions.

The ROTATION_INFO dict produced by RotateImage carries all the metadata
needed to perform the exact inverse transformation.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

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


def _center_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Crop img to target_w × target_h from the centre."""
    w, h = img.size
    left = max(0, (w - target_w) // 2)
    top  = max(0, (h - target_h) // 2)
    right  = left + min(target_w, w)
    bottom = top  + min(target_h, h)
    return img.crop((left, top, right, bottom))


# ---------------------------------------------------------------------------
# Node class
# ---------------------------------------------------------------------------

class RestoreRotatedImage:
    """
    Reverse the rotation applied by RotateImage and crop back to the
    original image dimensions.

    Typical workflow
    ----------------
    RotateImage → [processing nodes] → RestoreRotatedImage

    The ROTATION_INFO output of RotateImage must be wired directly into
    this node's rotation_info input.
    """

    CATEGORY = "image/transform"
    FUNCTION = "restore"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — ComfyUI naming convention
        return {
            "required": {
                "image": ("IMAGE",),
                "rotation_info": ("ROTATION_INFO",),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def restore(
        self,
        image: torch.Tensor,
        rotation_info: dict,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        image:
            Processed rotated IMAGE tensor, shape (B, H', W', C), float32 in [0, 1].
        rotation_info:
            Dict produced by RotateImage containing:
              - angle (float): original rotation angle in degrees
              - original_width (int): target crop width
              - original_height (int): target crop height
              - interpolation (str): interpolation method key
        mask:
            Optional processed MASK tensor, shape (B, H', W'), float32 in [0, 1].

        Returns
        -------
        (restored_image, restored_mask) — both cropped to (original_height, original_width).
        """
        angle: float = rotation_info["angle"]
        orig_w: int  = rotation_info["original_width"]
        orig_h: int  = rotation_info["original_height"]
        interpolation: str = rotation_info.get("interpolation", _DEFAULT_INTERPOLATION)

        resample = _RESAMPLE_MAP.get(interpolation, _RESAMPLE_MAP[_DEFAULT_INTERPOLATION])
        reverse_angle = -angle

        # --- Restore images ---
        restored_images = []
        for i in range(image.shape[0]):
            pil_img = _tensor_to_pil(image[i])
            rotated_back = pil_img.rotate(
                reverse_angle,
                resample=resample,
                expand=True,
                fillcolor=(0, 0, 0),
            )
            cropped = _center_crop(rotated_back, orig_w, orig_h)
            restored_images.append(_pil_to_tensor(cropped))
        out_image = torch.stack(restored_images, dim=0)

        # --- Restore masks ---
        if mask is not None:
            restored_masks = []
            for i in range(mask.shape[0]):
                pil_mask = _mask_to_pil(mask[i])
                rotated_back_m = pil_mask.rotate(
                    reverse_angle,
                    resample=resample,
                    expand=True,
                    fillcolor=0,
                )
                cropped_m = _center_crop(rotated_back_m, orig_w, orig_h)
                restored_masks.append(_pil_to_mask(cropped_m))
            out_mask = torch.stack(restored_masks, dim=0)
        else:
            out_mask = torch.zeros(
                (image.shape[0], orig_h, orig_w), dtype=torch.float32
            )

        return (out_image, out_mask)
