# Parameter-aware high-fidelity microstructure generation using stable diffusion

![Overview](assets/01-overview.png)
Two-stage workflow for parameter-aware microstructure generation and validation. (a) Stage 1: fine-tune SD3.5-Large using textual descriptions with continuous and categorical conditions. (b) Stage 2: perform semantic segmentation of real and generated images to identify microconstituents and quantify microstructures using physical descriptors and spatial statistics.


## 1. Project Overview
This repository implements a parameter-aware diffusion pipeline for controllable microstructure generation. We adapt Stable Diffusion 3.5 Large to the materials domain using DreamBooth + LoRA, while injecting continuous (e.g., temperature/time/magnification) and categorical (e.g., cooling method/microconstituent) variables directly into the model’s conditioning. To validate realism beyond visual inspection, we provide a semantic segmentation–based evaluation workflow that enables physical descriptor and spatial statistics comparisons between real and generated microstructures, and we demonstrate portability across datasets (UHCS and Aachen-Heerlen). The framework is applicable to other image domains where paired continuous metadata and/or categorical labels are available.


> **Hardware note:** SD3.5-Large is compute-intensive. Fine-tuning is intended for GPU environments. It is recommended to use RTX A6000 (48GB) or A100 (80 GB). You can try with RTX 4090, etc. by using smaller batch sizes or lower rank (r=2,4, etc.).


---

## 2. Method and Reference
For full method details, experiments, and scientific context, see the paper:
- https://doi.org/10.1016/j.aei.2025.104080



![Results](assets/02-framework.png)

## 3. Key Features
- DreamBooth-style **LoRA** training on **SD3.5-Large** with **continuous + categorical** conditioning.
- Two built-in parameter schemas:
  - `Aachen`: phase / temperature / distance + categorical conditions
  - `UHCS`: temperature / time / magnification + cooling / microstructure class
- Schema-aware conditioning (parameter parsing + injection aligned with the selected schema).
- Configurable output/checkpoint/log paths via CLI arguments.

---

## 4. Quickstart
```bash
git remote set-url origin https://github.com/tuyencuong/sd35-dreambooth-lora-param-aware.git
cd sd35-dreambooth-lora-param-aware

python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# Single-GPU Aachen example
bash scripts/train_aachen.sh /path/to/aachen/train ./outputs/aachen_demo
```

---

## 5. Installation

### Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### PyTorch / CUDA notes

* Install a CUDA-compatible PyTorch build for your GPU/driver.
* `bf16` is recommended on Ampere+ NVIDIA GPUs; otherwise use `fp16`.
* For OOM errors: reduce batch size, increase gradient accumulation, and/or reduce LoRA rank.

---

## 6. Model Preparation (SD3.5-Large)

Download SD3.5-Large from Hugging Face:

* [https://huggingface.co/stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)

Use it via CLI argument:

```bash
--pretrained_model_name_or_path stabilityai/stable-diffusion-3.5-large
```

If needed, authenticate first:

```bash
huggingface-cli login
```

> You may need to accept the model terms on the Hugging Face page before download.


## Our checkpoints (Shared via Hugging Face)

Pretrained / shared checkpoints (LoRA weights and related artifacts) are published here:

- https://huggingface.co/Hoang-Cuong/SD3.5-for-continuous-and-categorical-conditions/tree/main

### Recommended download workflow

```bash
HF_REPO_ID=Hoang-Cuong/SD3.5-for-continuous-and-categorical-conditions \
bash scripts/download_checkpoints.sh
```

> **Note:** Due to iterative development and storage constraints during the project, we only provide **two representative LoRA checkpoints** in the Hugging Face repository. These checkpoints are shared as **reference baselines** and may not be the globally best-performing variants for every dataset or training setup. For best results, we recommend fine-tuning on your own dataset using the training instructions in this repository. After the paper was accepted, most intermediate checkpoints were removed to save storage, and these two checkpoints are the remaining preserved versions.

---
## 7. Data Preparation

Expected dataset format (instance dataset):

```text
data/
  train/
    img_0001.png
    img_0001.txt
    img_0002.jpg
    img_0002.txt
    ...
```

Rules:

* Each image must have a same-stem `.txt` prompt file (e.g., `img_0001.png` + `img_0001.txt`).
* Prompt text should contain the process conditions required by your chosen schema (`Aachen` or `UHCS`).
* Recommended image formats: `.png`, `.jpg`, `.jpeg`
  (Other formats may work but are not guaranteed across all loaders.)

---

## 8. Training

### Canonical training entry (Aachen example)

> This pipeline uses per-image prompt files (`.txt`) for conditioning.

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml src/train.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3.5-large \
  --instance_data_dir ./data/train \
  --output_dir ./outputs/run1 \
  --param_schema Aachen \
  --train_batch_size 6 \
  --learning_rate 8e-5 \
  --text_encoder_lr 1e-6 \
  --rank 256 \
  --max_train_steps 20000 \
  --checkpointing_steps 2000 \
  --mixed_precision bf16 \
  --seed 42
```

### Fine-tuning on a custom dataset (UHCS example)

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml src/train.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3.5-large \
  --instance_data_dir ./data/custom/train \
  --output_dir ./outputs/custom_finetune \
  --param_schema UHCS \
  --train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --max_train_steps 8000 \
  --checkpointing_steps 1000 \
  --seed 123 \
  --deterministic
```

### Key arguments

* `--instance_data_dir`: training image/prompt folder.
* `--output_dir`: checkpoints/logs destination.
* `--param_schema`: conditioning schema (`Aachen` or `UHCS`).
* `--seed` and `--deterministic`: reproducibility controls.


### Outputs

By default, training writes:

* checkpoints: `output_dir/checkpoint-*`
* logs: `output_dir/logs/`
* final export: `output_dir/final_checkpoint/` (or equivalent export folder defined by the trainer)

### Troubleshooting

* OOM errors: lower `--train_batch_size`, enable gradient accumulation, reduce resolution, and/or reduce LoRA rank.
* Condition/token mismatch: ensure the dataset prompt style matches the selected schema parser.
* Slow startup: expected when first downloading SD3.5 and building tokenizer/model caches.

---

## 9. Inference

This section shows how to generate microstructure images from a trained checkpoint.

> **Assumptions**
> - Activate the project environment first.
> - Use a local SD3.5 base model path (or Hugging Face model ID with access).
> - Each checkpoint directory must contain LoRA weights (`pytorch_lora_weights.safetensors` or `model.safetensors`).
> - Prompt/conditions must match the selected schema (Aachen or UHCS).

Activate environment:

```bash
source .venv/bin/activate
```

Single-case inference (Aachen-style example):

```bash
python src/inference.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-3.5-large \
  --checkpoint_dir ./outputs/run1/final_checkpoint \
  --prompt "microstructure <num:phase_temp> <num:dist_edge> <cat:A_type> <cat:direction> <cat:angle>" \
  --numeric_params_json '{"phase_temp":850,"dist_edge":5}' \
  --categorical_params_json '{"A_type":"1","direction":"horizontal","angle":"perpendicular"}' \
  --param_schema Aachen \
  --num_images 1 \
  --num_inference_steps 30 \
  --guidance_scale 2.0 \
  --output_dir ./outputs/inference_single \
  --save_metadata
```

Batch inference (all your validation/testing cases (.txt files) in the corresponding folders):

```bash
python src/inference.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-3.5-large \
  --checkpoint_dir ./checkpoints/checkpoint-22000-UHCS_only_parameters \
  --input_dir ../test_conditions \
  --max_cases 5 \
  --param_schema UHCS \
  --num_images 1 \
  --num_inference_steps 8 \
  --output_dir ./outputs/inference_all_cases \
  --save_metadata
```

Seed behavior in batch mode:

- Default (`--seed_mode offset`): uses `seed + case_index` to avoid near-identical outputs across cases.
- `--seed_mode fixed`: reuses the same seed for all cases (useful for strict controlled comparisons).
- `--seed_mode random`: samples a new random seed per case.

Helper script (Aachen checkpoint):

```bash
bash scripts/infer_aachen.sh /path/to/stable-diffusion-3.5-large ./checkpoints/checkpoint-20000-Aachen ./outputs/inference_aachen
```

## 10. Results (Examples)

![Results](assets/03-Results.png)

---

## 11. Semantic Segmentation

Segmentation code and usage guide are maintained in a separate repository and are not bundled in this release.
Please refer our code for segmentation here:
https://github.com/tuyencuong/Semantic-segmentation-on-UHCS-and-Aachen

---

## 12. Acknowledgements / Upstream References

This repository builds on and is inspired by the following upstream projects and resources:

1. Stable Diffusion: https://github.com/CompVis/stable-diffusion

2. Transformers Diffusions: https://github.com/facebookresearch/DiT

3. Latent Diffusion Models: https://github.com/CompVis/latent-diffusion

4. Stable Diffusion 3.5 Large model card (Stability AI, Hugging Face): https://huggingface.co/stabilityai/stable-diffusion-3.5-large

5. 🤗 Diffusers (Hugging Face): https://github.com/huggingface/diffusers

6. SD3.5 reference implementation (Stability AI): https://github.com/Stability-AI/sd3.5

---

## 13. License
The code in this repository is released under the **Apache-2.0** License (see `LICENSE`).

**Important notes:**
- Pretrained model weights and upstream model usage remain subject to their respective licenses/terms (e.g., SD3.5-Large on Hugging Face).
- Verify your intended use (including commercial use) against upstream model terms.
- If you use this code or the released checkpoints in academic work, please **cite the paper** below.

---

## 14. Citation

```bibtex
@article{
  title        = {Parameter-aware high-fidelity microstructure generation using stable diffusion},
  journal      = {Advanced Engineering Informatics},
  volume       = {69},
  pages        = {104080},
  year         = {2026},
  month        = jan,
  doi          = {10.1016/j.aei.2025.104080},
  url          = {https://doi.org/10.1016/j.aei.2025.104080},
  publisher    = {Elsevier BV},
  author       = {Phan, Hoang Cuong; Tran, Minh Tien; Lee, Chihun; Kim, Hoheok; Oh, Sehyeok; Kim, Dong-Kyu; and Lee, Ho Won}
}
```
