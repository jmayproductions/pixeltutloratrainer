"""Export LoRA weights that satisfy the sensitivity threshold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export LoRA checkpoint with metadata")
    parser.add_argument("checkpoint_dir", type=Path, help="Directory with Lightning checkpoints")
    parser.add_argument("--output", type=Path, default=Path("exports/pixel_art_lora.safetensors"))
    parser.add_argument("--metadata", type=Path, default=Path("exports/metadata.json"))
    parser.add_argument("--min-sensitivity", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    best_checkpoint = None
    best_sensitivity = args.min_sensitivity
    for path in sorted(args.checkpoint_dir.glob("*.ckpt")):
        state = torch.load(path, map_location="cpu")
        sensitivity = state.get("min_sensitivity", 0.0)
        if sensitivity >= best_sensitivity:
            best_checkpoint = state
            best_sensitivity = sensitivity
    if best_checkpoint is None:
        raise RuntimeError("No checkpoint satisfied the sensitivity threshold")

    lora_state = {
        key: tensor
        for key, tensor in best_checkpoint["state_dict"].items()
        if "lora" in key or "attn_processor" in key
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(lora_state, args.output)
    metadata = {
        "sensitivity": best_sensitivity,
        "num_layers": len(lora_state),
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
