"""Conversions between ComfyUI IMAGE tensors and PIL, plus image prep helpers."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim == 4:
        image = image[0]
    image = image.detach().float().cpu().clamp(0, 1).numpy()
    image = (image * 255.0).round().astype(np.uint8)
    return Image.fromarray(image)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def _pil_has_useful_alpha(image: Image.Image) -> bool:
    if image.mode != "RGBA":
        return False
    alpha = np.asarray(image.getchannel("A"))
    return bool(np.any(alpha < 255))


def _pad_to_square(image: Image.Image, bg_color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    width, height = image.size
    if width == height:
        return image
    size = max(width, height)
    if image.mode == "RGBA":
        canvas = Image.new("RGBA", (size, size), (*bg_color, 0))
        canvas.paste(image, ((size - width) // 2, (size - height) // 2), image)
        return canvas
    canvas = Image.new("RGB", (size, size), bg_color)
    canvas.paste(image.convert("RGB"), ((size - width) // 2, (size - height) // 2))
    return canvas
