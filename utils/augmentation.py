"""Augmentation utilities tailored for pixel art LoRA training."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance


@dataclass
class AugmentationConfig:
    enable_smear: bool = True
    smear_intensity: float = 0.6
    enable_timing_jitter: bool = True
    timing_jitter_std: float = 0.015
    enable_horizontal_flip: bool = True
    enable_palette_jitter: bool = True
    palette_jitter_sigma: float = 4.0
    enable_lighting_variants: bool = True


def to_numpy(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGBA"))


def to_pil(array: np.ndarray) -> Image.Image:
    return Image.fromarray(array.astype(np.uint8), mode="RGBA").convert("RGB")


def synthetic_smear(image: Image.Image, motion_vector: Tuple[float, float], intensity: float) -> Image.Image:
    array = to_numpy(image)
    kernel_size = max(1, int(intensity * 8))
    dx, dy = motion_vector
    norm = max((dx ** 2 + dy ** 2) ** 0.5, 1e-6)
    dx, dy = dx / norm, dy / norm
    kx = np.linspace(-dx, dx, kernel_size)
    ky = np.linspace(-dy, dy, kernel_size)
    kernel = np.outer(ky, kx)
    kernel = kernel / np.sum(np.abs(kernel))
    smeared = np.zeros_like(array, dtype=np.float32)
    for channel in range(array.shape[2]):
        smeared[..., channel] = cv2.filter2D(array[..., channel], -1, kernel)
    return to_pil(np.clip(smeared, 0, 255))


def jitter_timing(duration: float, std: float) -> float:
    return float(max(0.01, random.gauss(duration, std)))


def palette_jitter(image: Image.Image, sigma: float) -> Image.Image:
    arr = np.array(image).astype(np.float32)
    noise = np.random.normal(0.0, sigma, size=arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def lighting_variants(image: Image.Image) -> List[Image.Image]:
    enhancer = ImageEnhance.Brightness(image)
    return [enhancer.enhance(factor) for factor in (0.85, 1.0, 1.15)]


def horizontal_flip(image: Image.Image) -> Image.Image:
    return image.transpose(Image.FLIP_LEFT_RIGHT)


def apply_augmentations(
    image: Image.Image,
    duration: float,
    config: AugmentationConfig,
    motion_vector: Tuple[float, float] = (1.0, 0.0),
) -> List[tuple[Image.Image, float]]:
    outputs: List[tuple[Image.Image, float]] = [(image, duration)]

    if config.enable_smear:
        outputs.append((synthetic_smear(image, motion_vector, config.smear_intensity), duration))

    if config.enable_horizontal_flip:
        outputs.append((horizontal_flip(image), duration))

    if config.enable_palette_jitter:
        outputs.append((palette_jitter(image, config.palette_jitter_sigma), duration))

    if config.enable_lighting_variants:
        outputs.extend((variant, duration) for variant in lighting_variants(image))

    if config.enable_timing_jitter:
        outputs = [
            (frame, jitter_timing(duration, config.timing_jitter_std))
            for frame, duration in outputs
        ]

    return outputs
