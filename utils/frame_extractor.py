"""Utilities for extracting frames and metadata from tutorial GIFs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import imageio.v3 as iio
import numpy as np
from PIL import Image


@dataclass
class FrameRecord:
    """Representation of a single frame extracted from a GIF."""

    image: Image.Image
    duration: float
    tutorial_name: str
    phase: str
    frame_index: int

    def to_metadata(self) -> dict:
        return {
            "tutorial": self.tutorial_name,
            "phase": self.phase,
            "frame_index": self.frame_index,
            "duration": self.duration,
        }


class GIFFrameExtractor:
    """Extract frames from GIF tutorials while preserving timing metadata."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def extract(self, gif_path: Path, tutorial_name: str) -> List[FrameRecord]:
        gif_path = Path(gif_path)
        frames: List[FrameRecord] = []
        raw = iio.imread(gif_path, index=None, plugin="pillow")
        durations = self._read_durations(gif_path, len(raw))

        for index, (array, duration) in enumerate(zip(raw, durations)):
            img = Image.fromarray(array)
            phase = self._infer_phase(gif_path.stem, index)
            record = FrameRecord(
                image=img,
                duration=duration,
                tutorial_name=tutorial_name,
                phase=phase,
                frame_index=index,
            )
            self._persist_frame(record, tutorial_name)
            frames.append(record)
        return frames

    def _persist_frame(self, record: FrameRecord, tutorial_name: str) -> None:
        tutorial_dir = self.cache_dir / tutorial_name
        tutorial_dir.mkdir(parents=True, exist_ok=True)
        phase_dir = tutorial_dir / record.phase
        phase_dir.mkdir(exist_ok=True)
        frame_path = phase_dir / f"{record.frame_index:05d}.png"
        record.image.save(frame_path)

        metadata_path = tutorial_dir / "metadata.jsonl"
        with metadata_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_metadata()) + "\n")

    @staticmethod
    def _read_durations(gif_path: Path, total_frames: int) -> Iterable[float]:
        """Return per-frame durations in seconds with sensible fallbacks."""
        durations: List[float] = []
        with Image.open(gif_path) as gif:
            for _ in range(total_frames):
                raw_duration = gif.info.get("duration", 100) / 1000.0
                durations.append(float(np.clip(raw_duration, 0.01, 1.0)))
                gif.seek(gif.tell() + 1)
        if not durations:
            durations = [0.1] * total_frames
        return durations

    @staticmethod
    def _infer_phase(stem: str, frame_index: int) -> str:
        """Best-effort heuristic to assign motion phases based on filename markers."""
        normalized = stem.lower()
        if "smear" in normalized:
            return "smear"
        if "anticipation" in normalized or frame_index < 2:
            return "anticipation"
        if "impact" in normalized or "hit" in normalized:
            return "impact"
        if "recovery" in normalized or frame_index > 8:
            return "recovery"
        return "idle"
