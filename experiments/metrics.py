import math
from typing import Iterable, Sequence

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_func


def bit_accuracy(expected_bits, recovered_bits):
    expected = np.asarray(expected_bits).reshape(-1)
    recovered = np.asarray(recovered_bits).reshape(-1)
    if expected.shape != recovered.shape:
        raise ValueError(
            f"Bit arrays must match in shape, got {expected.shape} and {recovered.shape}."
        )
    if expected.size == 0:
        raise ValueError("Bit arrays are empty.")
    return float(np.mean(expected == recovered))


def _as_uint8_rgb(image):
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image with shape (H, W, 3), got {arr.shape}.")
    if arr.dtype == np.uint8:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        return np.round(arr * 255.0).astype(np.uint8)
    arr = np.asarray(arr)
    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)


def psnr(img_a, img_b):
    a = _as_uint8_rgb(img_a).astype(np.float32)
    b = _as_uint8_rgb(img_b).astype(np.float32)
    if a.shape != b.shape:
        raise ValueError(f"PSNR requires same-shaped images, got {a.shape} and {b.shape}.")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return 100.0
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def ssim(img_a, img_b):
    a = _as_uint8_rgb(img_a)
    b = _as_uint8_rgb(img_b)
    if a.shape != b.shape:
        raise ValueError(f"SSIM requires same-shaped images, got {a.shape} and {b.shape}.")
    return float(ssim_func(a, b, channel_axis=-1, data_range=255.0))


def lpips_distance(img_a, img_b):
    a = _as_uint8_rgb(img_a)
    b = _as_uint8_rgb(img_b)
    if a.shape != b.shape:
        raise ValueError(f"LPIPS requires same-shaped images, got {a.shape} and {b.shape}.")

    model = lpips.LPIPS(net="alex").eval()
    tensor_a = torch.from_numpy(np.transpose(a, (2, 0, 1))).float() / 255.0
    tensor_b = torch.from_numpy(np.transpose(b, (2, 0, 1))).float() / 255.0
    tensor_a = tensor_a.unsqueeze(0)
    tensor_b = tensor_b.unsqueeze(0)
    with torch.no_grad():
        distance = model(tensor_a, tensor_b)
    return float(distance.item())
