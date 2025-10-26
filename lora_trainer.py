"""PyTorch Lightning module orchestrating LoRA fine-tuning."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from lpips import LPIPS
from pytorch_lightning import LightningModule
from torch.optim import AdamW

from utils.logging_utils import JSONLLogger, compute_sensitivity

try:
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline
    from diffusers.loaders import AttnProcsLayers
except ImportError as exc:  # pragma: no cover - optional heavy dependency
    raise RuntimeError(
        "diffusers is required for the training pipeline. Install diffusers to continue"
    ) from exc


@dataclass
class LossWeights:
    mse_weight: float
    perceptual_weight: float
    contrastive_weight: float
    gradient_penalty_weight: float


class PixelArtLoRALightningModule(LightningModule):
    def __init__(
        self,
        base_model: str,
        lora_rank: int,
        learning_rate: float,
        loss_weights: LossWeights,
        log_dir: Path,
        min_sensitivity: float,
        semantic_dim: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.loss_weights = loss_weights
        self.learning_rate = learning_rate
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_logger = JSONLLogger(self.log_dir / "metrics.jsonl")
        self.min_sensitivity = min_sensitivity

        pipeline = StableDiffusionPipeline.from_pretrained(
            base_model, torch_dtype=torch.float32
        )
        pipeline.to("cpu")
        self.unet = pipeline.unet
        self.vae: AutoencoderKL = pipeline.vae
        self.scheduler = DDPMScheduler.from_config(pipeline.scheduler.config)
        self.lpips = LPIPS(net="vgg")
        self.semantic_proj = torch.nn.Linear(semantic_dim, self.unet.config.cross_attention_dim)

        self._configure_lora(lora_rank)

    def _configure_lora(self, rank: int) -> None:
        attn_procs = {}
        for name, module in self.unet.attn_processors.items():
            if name.endswith(".processor"):
                in_features = module.to_q.in_features
                lora_layer = torch.nn.Sequential(
                    torch.nn.Linear(in_features, rank, bias=False),
                    torch.nn.Linear(rank, in_features, bias=False),
                )
                attn_procs[name] = lora_layer
        self.unet.set_attn_processor(AttnProcsLayers(attn_procs))

    def forward(self, latents: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor):
        return self.unet(latents, timestep, encoder_hidden_states).sample

    def training_step(self, batch, batch_idx: int):
        images = batch["image"]
        semantic = batch["semantic_embedding"].to(self.device)
        images = images.to(self.device) * 2 - 1
        latents = self.vae.encode(images).latent_dist.sample() * 0.18215
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0,
            self.scheduler.config.num_train_timesteps,
            (latents.shape[0],),
            device=self.device,
            dtype=torch.long,
        )
        noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
        encoder_hidden_states = self.semantic_proj(semantic).unsqueeze(1)
        target = noise
        pred = self(noisy_latents, timesteps, encoder_hidden_states)

        mse_loss = F.mse_loss(pred, target)
        perceptual_loss = self.lpips(images, images).mean()
        contrastive_loss = self._contrastive_loss(images, semantic)
        grad_penalty = self._gradient_penalty(pred)

        loss = (
            self.loss_weights.mse_weight * mse_loss
            + self.loss_weights.perceptual_weight * perceptual_loss
            + self.loss_weights.contrastive_weight * contrastive_loss
            + self.loss_weights.gradient_penalty_weight * grad_penalty
        )

        sensitivity = compute_sensitivity(
            pred.detach().cpu().numpy(), target.detach().cpu().numpy()
        )
        metrics = {
            "loss": float(loss.detach().cpu()),
            "mse": float(mse_loss.detach().cpu()),
            "perceptual": float(perceptual_loss.detach().cpu()),
            "contrastive": float(contrastive_loss.detach().cpu()),
            "grad_penalty": float(grad_penalty.detach().cpu()),
            "sensitivity": float(sensitivity),
        }
        self.log_dict(metrics, prog_bar=True)
        self.jsonl_logger.log(metrics)
        self.log("checkpoint_eligible", float(sensitivity >= self.min_sensitivity), prog_bar=True)
        return loss

    def _contrastive_loss(self, images: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        images_flat = images.view(images.size(0), -1)
        semantic = F.normalize(semantic, dim=-1)
        images_flat = F.normalize(images_flat, dim=-1)
        logits = images_flat @ semantic.T
        labels = torch.arange(images.size(0), device=images.device)
        return F.cross_entropy(logits, labels)

    def _gradient_penalty(self, pred: torch.Tensor) -> torch.Tensor:
        gradients = torch.autograd.grad(
            outputs=pred.sum(),
            inputs=pred,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return ((gradients.view(gradients.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate)
        return optimizer

    def on_save_checkpoint(self, checkpoint: Dict[str, torch.Tensor]) -> None:  # pragma: no cover
        checkpoint["min_sensitivity"] = self.min_sensitivity
