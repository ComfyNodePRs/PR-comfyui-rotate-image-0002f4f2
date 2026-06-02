"""
RestoreRotatedImage — ComfyUI custom node.

Reverses the rotation applied by RotateImage: rotates the processed image
back by the negative of the original angle, then centre-crops to the
original dimensions.

The ROTATION_INFO dict produced by RotateImage carries all the metadata
needed to perform the exact inverse transformation.
"""

from typing import Optional, Tuple

import torch

from ri_utils.rotation import (
    DEFAULT_INTERPOLATION,
    INTERPOLATION_METHODS,
    center_crop,
    mask_tensor_to_pil,
    pil_to_mask_tensor,
    pil_to_tensor,
    rotate_pil_image,
    rotate_pil_mask,
    tensor_to_pil,
)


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
            Processed rotated IMAGE tensor, shape (B, H', W', C),
            float32 in [0, 1].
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
        (restored_image, restored_mask)
            Both cropped to (original_height, original_width).
        """
        angle: float = rotation_info["angle"]
        orig_w: int = rotation_info["original_width"]
        orig_h: int = rotation_info["original_height"]
        interpolation: str = rotation_info.get("interpolation", DEFAULT_INTERPOLATION)

        resample = INTERPOLATION_METHODS.get(
            interpolation, INTERPOLATION_METHODS[DEFAULT_INTERPOLATION]
        )

        # Reverse angle: rotate back by -angle
        reverse_angle = -angle

        restored_images = []
        for i in range(image.shape[0]):
            pil_img = tensor_to_pil(image[i])

            # Step 1: rotate back.
            # We use expand=True so the full rotated content is visible,
            # then centre-crop to the original dimensions.
            # This correctly handles cases where the processed image has
            # slightly different dimensions than the original rotated canvas
            # (e.g. after upscaling or other size-altering nodes).
            rotated_back = rotate_pil_image(
                pil_img,
                angle=reverse_angle,
                resample=resample,
                expand=True,
                fill_color=(0, 0, 0),
            )

            # Step 2: centre-crop to original dimensions
            cropped = center_crop(rotated_back, orig_w, orig_h)
            restored_images.append(pil_to_tensor(cropped))

        out_image = torch.stack(restored_images, dim=0)

        # --- Mask ---
        if mask is not None:
            restored_masks = []
            for i in range(mask.shape[0]):
                pil_mask = mask_tensor_to_pil(mask[i])
                rotated_back_m = rotate_pil_mask(
                    pil_mask,
                    angle=reverse_angle,
                    resample=resample,
                    expand=True,
                )
                cropped_m = center_crop(rotated_back_m, orig_w, orig_h)
                restored_masks.append(pil_to_mask_tensor(cropped_m))
            out_mask = torch.stack(restored_masks, dim=0)
        else:
            # Emit a black (all-zero) mask matching the restored image size
            out_mask = torch.zeros(
                (image.shape[0], orig_h, orig_w), dtype=torch.float32
            )

        return (out_image, out_mask)
