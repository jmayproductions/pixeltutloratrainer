"""Entry point for training the pixel art LoRA adapter."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from dataset import PixelArtLoRADataset
from lora_trainer import LossWeights, PixelArtLoRALightningModule
from utils.augmentation import AugmentationConfig
from utils.semantic_tagger import SemanticTagger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pixel art LoRA adapter")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--accelerator", type=str, default=None)
    parser.add_argument("--devices", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    cfg = OmegaConf.load(path)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch])
    semantics = torch.stack([item["semantic_embedding"] for item in batch])
    motion = torch.stack([item["motion_delta"] for item in batch])
    durations = torch.tensor([item["duration"] for item in batch], dtype=torch.float32)
    return {
        "image": images,
        "semantic_embedding": semantics,
        "motion_delta": motion,
        "duration": durations,
        "phase": [item["phase"] for item in batch],
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    augmentation = AugmentationConfig(**config["augmentation"])
    semantic_tagger = SemanticTagger()
    dataset = PixelArtLoRADataset(
        manifest_path=Path(config["data"]["manifest_path"]),
        semantic_tagger=semantic_tagger,
        augmentation_config=augmentation,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    loss_weights = LossWeights(**config["loss"])
    model = PixelArtLoRALightningModule(
        base_model=config["training"]["base_model"],
        lora_rank=config["training"]["lora_rank"],
        learning_rate=config["training"]["learning_rate"],
        loss_weights=loss_weights,
        log_dir=Path(config["training"]["log_dir"]),
        min_sensitivity=config["data"]["min_sensitivity"],
        semantic_dim=semantic_tagger.embedding_dim,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=config["training"]["checkpoint_dir"],
        monitor="checkpoint_eligible",
        mode="max",
        save_top_k=1,
        filename="pixel-art-lora-{epoch:03d}",
    )
    early_stopping = EarlyStopping(
        monitor="loss",
        patience=config["training"]["early_stopping_patience"],
    )
    logger = TensorBoardLogger(config["training"]["log_dir"], name="pixel_art_lora")

    trainer = Trainer(
        accelerator=args.accelerator or config["training"].get("accelerator", "auto"),
        devices=args.devices or "auto",
        precision=config["training"].get("precision", "bf16-mixed"),
        max_epochs=config["training"]["max_epochs"],
        accumulate_grad_batches=config["training"].get("gradient_accumulation", 1),
        callbacks=[checkpoint_callback, early_stopping],
        logger=logger,
    )

    trainer.fit(model, dataloader)


if __name__ == "__main__":
    main()
