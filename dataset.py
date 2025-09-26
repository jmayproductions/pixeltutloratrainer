"""Dataset utilities for pixel art LoRA training."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.augmentation import AugmentationConfig, apply_augmentations
from utils.semantic_tagger import SemanticTagger


def default_motion_delta(current: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    if previous is None:
        return np.zeros_like(current)
    delta = current.astype(np.float32) - previous.astype(np.float32)
    return delta / 255.0


class PixelArtLoRADataset(Dataset[dict]):
    """Dataset that returns augmented tutorial frames with semantic conditioning."""

    def __init__(
        self,
        manifest_path: Path,
        semantic_tagger: SemanticTagger,
        augmentation_config: AugmentationConfig,
        motion_delta_fn: Callable[[np.ndarray, np.ndarray | None], np.ndarray] = default_motion_delta,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.semantic_tagger = semantic_tagger
        self.augmentation_config = augmentation_config
        self.motion_delta_fn = motion_delta_fn
        self.transform = transform or self.default_transform
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        self.samples: List[dict] = self._load_manifest()

    def _load_manifest(self) -> List[dict]:
        samples: List[dict] = []
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                samples.append(json.loads(line))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        record = self.samples[idx]
        image_path = Path(record["frame_path"])
        image = Image.open(image_path).convert("RGB")
        prior_frame = None
        if record.get("previous_frame"):
            prior_frame = np.array(Image.open(record["previous_frame"]))
        augmented = apply_augmentations(
            image,
            record["duration"],
            self.augmentation_config,
            motion_vector=tuple(record.get("motion_vector", (1.0, 0.0))),
        )
        semantic_vector = self.semantic_tagger.build_semantic_vector(record.get("semantic_tags", []))
        frame, duration = augmented[0]
        tensor = self.transform(frame)
        motion_delta = self.motion_delta_fn(np.array(frame), prior_frame)
        sample = {
            "image": tensor,
            "semantic_embedding": torch.from_numpy(semantic_vector),
            "motion_delta": torch.from_numpy(motion_delta.astype(np.float32)),
            "duration": duration,
            "phase": record.get("phase", "idle"),
        }
        return sample

    @staticmethod
    def default_transform(image: Image.Image) -> torch.Tensor:
        array = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return tensor
