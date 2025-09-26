# Pixel Art LoRA Trainer

This repository provides a modular pipeline for preparing procedural pixel art animation datasets and fine-tuning LoRA adapters tailored to Slynyrd-style tutorials. It covers GIF ingestion, OCR-based semantic tagging, augmentation, composite losses, and quality gating so that trained adapters preserve motion nuance in smear/anticipation loops and lighting-aware environment studies.

## Workflow Overview

1. **Prepare Dataset**
   ```bash
   python scripts/prepare_dataset.py ./tutorials --output data/manifest.jsonl --cache data/cache
   ```
   * Extracts frames from all GIF tutorials while preserving frame durations.
   * Performs OCR and semantic parsing to attach tags such as `anticipation`, `smear`, or `isometric_house`.
   * Stores an indexed manifest consumed by the dataset loader.

2. **Configure Training**
   * Edit `configs/default.yaml` to adjust:
     * `training.lora_rank` – higher ranks capture more nuance at the cost of VRAM.
     * `augmentation.smear_intensity` and `augmentation.timing_jitter_std` to tune motion exaggeration.
     * `data.min_sensitivity` to change the quality gate threshold.

3. **Launch Training**
   ```bash
   python train.py --config configs/default.yaml --accelerator cuda --devices 1
   ```
   * Logs metrics to TensorBoard and `logs/metrics.jsonl`.
   * Applies a composite loss (40% MSE, 30% perceptual, 25% contrastive, 5% gradient penalty).
   * Uses early stopping (patience 15) and only checkpoints when sensitivity ≥ 0.5.

4. **Export LoRA Weights**
   ```bash
   python scripts/export_lora.py checkpoints --output exports/pixel_art_lora.safetensors
   ```
   * Extracts attention processor weights into a safetensors package.
   * Writes metadata with the achieved sensitivity score.

## Adding New Tutorials

* Drop additional GIFs into `tutorials/`. Filenames that include markers such as `anticipation`, `smear`, or `impact` help phase heuristics.
* Provide high-contrast annotations so OCR can map to tutorial concepts (3/4 houses, rim light, hit sparks, etc.).
* Re-run `prepare_dataset.py` to update the manifest.

## Example Prompts for PixelLoop Forge

* `pixel loop forge:: chibi fighter performing a smear punch, vibrant palette`
* `pixel art isometric cottage at dusk with bounce lighting, slynyrd style`
* `flux render:: pixelated impact frame with creative hit sparks and rim lighting`

## Extensibility Hooks

* Replace `SemanticTagger`'s encoder model for domain-specific embeddings.
* Extend `utils/augmentation.py` with adversarial or differentiable rendering checks.
* Modify `lora_trainer.py` to integrate discriminator heads or advanced perceptual metrics.
