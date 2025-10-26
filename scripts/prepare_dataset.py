"""Prepare dataset manifest by extracting frames and semantic tags."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.progress import track

from utils.frame_extractor import GIFFrameExtractor
from utils.ocr_parser import SemanticParser, run_ocr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare dataset manifest from tutorials")
    parser.add_argument("tutorials_dir", type=Path, help="Directory containing tutorial GIFs")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--ocr-language", type=str, default="eng")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extractor = GIFFrameExtractor(args.cache)
    parser = SemanticParser()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as manifest:
        for gif_path in track(sorted(args.tutorials_dir.glob("**/*.gif")), description="Extracting"):
            tutorial_name = gif_path.stem
            frames = extractor.extract(gif_path, tutorial_name)
            for idx, frame in enumerate(frames):
                ocr_text = run_ocr(frame.image, language=args.ocr_language)
                tags = parser.parse(ocr_text)
                previous_path = None
                if idx > 0:
                    previous_frame = frames[idx - 1]
                    previous_path = (
                        args.cache
                        / tutorial_name
                        / previous_frame.phase
                        / f"{previous_frame.frame_index:05d}.png"
                    )
                record = {
                    "frame_path": str(args.cache / tutorial_name / frame.phase / f"{frame.frame_index:05d}.png"),
                    "duration": frame.duration,
                    "phase": frame.phase,
                    "tutorial": tutorial_name,
                    "semantic_tags": tags,
                    "motion_vector": [1.0, 0.0],
                    "previous_frame": str(previous_path) if previous_path else None,
                }
                manifest.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
