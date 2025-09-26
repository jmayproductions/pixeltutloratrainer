# Codex Prompt: Procedural Pixel Art LoRA Trainer

You are Codex, an elite code generation system. Build a fully automated Python project for training LoRA adapters that specialize in procedural pixel art animation, leveraging the uploaded Slynyrd tutorials and associated GIFs. Generate a complete repository with modular source files, configuration examples, documentation, and sensible defaults.

## Project Scaffold
Create the following structure (feel free to add more helpers if needed):

```
.
├── README-GENERATED.md
├── requirements.txt
├── train.py
├── dataset.py
├── lora_trainer.py
├── configs/
│   └── default.yaml
├── utils/
│   ├── __init__.py
│   ├── frame_extractor.py
│   ├── ocr_parser.py
│   ├── semantic_tagger.py
│   ├── augmentation.py
│   └── logging_utils.py
└── scripts/
    ├── prepare_dataset.py
    └── export_lora.py
```

## Core Requirements

1. **Dataset Ingestion**
   - Accept `.gif` tutorial inputs (e.g., stance → smear → hit → recovery loops).
   - Extract every frame while preserving per-frame duration metadata (e.g., 0.05s and 0.1s timings) using Pillow or imageio.
   - Store extracted frames in an organized cache directory that records tutorial name, action phase, and frame index.

2. **Semantic Parsing & Tagging**
   - Run OCR (pytesseract or easyocr) on frames to capture tutorial annotations like "stance", "smear", "anticipation", "lighting tips".
   - Normalize text via a parser that maps tutorial concepts to semantic tags informed by Slynyrd lessons:
     - Character motion: anticipation, smear, impact, recoil, recovery.
     - Environment design: 3/4 house construction, isometric cube, isometric house projection.
     - Lighting & shading: rim light, top light, bounce light.
     - VFX: hit sparks, creative hit effects.
   - Embed the semantic tags using a text encoder (e.g., CLIP or SentenceTransformers) and associate them with each frame.

3. **Feature Encoding**
   - Assemble a dataset class that yields tuples containing:
     - Visual tensor (normalized RGB frame).
     - Semantic embedding tensor (text hints).
     - Movement vectors derived from frame-to-frame optical flow or simple pixel differencing to capture motion deltas.
   - Include metadata for frame timing to support temporal weighting during training.

4. **Augmentation**
   - Augment the dataset with:
     - Synthetic smear frames generated via directional blur along motion vectors.
     - Timing jitter that perturbs frame durations while respecting the 0.05s / 0.1s baseline.
     - Horizontal flips, palette jitter (within controlled ranges), and lighting variations guided by tutorial lighting tips.
   - Provide configuration flags to enable/disable each augmentation and parameters (e.g., smear intensity multiplier, timing jitter range).

5. **LoRA Training Pipeline**
   - Implement LoRA fine-tuning for Stable Diffusion / Flux / SDXL backbones using PyTorch Lightning or Accelerate (prefer CUDA acceleration).
   - Support adaptive LoRA rank and auto-scaling of learning rates based on dataset size.
   - Composite loss function weights:
     - 40% Mean Squared Error (reconstruction)
     - 30% perceptual loss (VGG or LPIPS)
     - 25% contrastive loss using positive/negative pairs to retain pixel art style
     - 5% gradient penalty to stabilize training
   - Include early stopping (patience = 15 epochs) and checkpointing.
   - Log metrics (loss components, sensitivity score, frame reconstruction fidelity) to TensorBoard and a lightweight JSONL log.

6. **Quality Gating**
   - Compute a sensitivity ratio metric (define clearly in code) that must exceed 0.5 to qualify a checkpoint.
   - Save LoRA checkpoints as `.safetensors` with metadata (style, motion focus, dataset summary).

7. **Utilities & Scripts**
   - `prepare_dataset.py`: orchestrates GIF ingestion, OCR tagging, augmentation previews, and dataset manifest generation.
   - `train.py`: parses configuration, initializes dataset and trainer, and launches training with distributed support.
   - `export_lora.py`: packages the best-performing LoRA checkpoint with metadata and example prompts for PixelLoop Forge.
   - `utils/logging_utils.py`: helper for sensitivity calculations, structured logging, and visualizations.

8. **Configuration**
   - Provide a default YAML config with sections for data, augmentation, training, and export settings. Document keys and sensible defaults, including where to tune LoRA rank and timing multipliers.

9. **Documentation**
   - Generate `README-GENERATED.md` summarizing:
     - Dataset creation workflow.
     - Training configuration (rank, epochs, learning rates).
     - Loss weighting scheme.
     - Instructions for adding new GIF tutorials and adjusting smear/anticipation parameters.
     - Example prompts demonstrating how to use the exported LoRA in Stable Diffusion / Flux / SDXL for pixel art animation.

10. **Coding Standards**
    - Write clear, well-documented Python code with type hints where practical.
    - Use modular design so new tutorial GIFs can be added without touching core trainer logic.
    - Prioritize GPU utilization and handle CPU fallbacks gracefully.

## Additional Notes

- Include guidance in comments on how to adjust frame timing multipliers and LoRA rank per project needs.
- Ensure the pipeline can handle both character animations (punches, combos) and environment assets (houses, cubes) by leveraging semantic tags and augmentation recipes tailored to each.
- Provide hooks for future extensions, such as integrating adversarial discriminators or differentiable rendering checks.

Return the full project with all necessary code, configs, and documentation in one response.
