#!/usr/bin/env python3
"""
Main training script for DreamBooth LoRA with SD3.5 and parameter conditioning
Modularized version of the original large training script
"""
import copy
import itertools
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

# Avoid tokenizer fork warnings/noise in multi-process training.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
    StableDiffusion3Pipeline,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_xformers_available
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from packaging import version
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import PretrainedConfig
import diffusers
import transformers

# Import our modular components - using absolute imports
from config import parse_args, CATEGORIES_VOCAB
from models import NumericEncoder, CategoricalEncoder
from dataset import DreamBoothDataset, PromptDataset, collate_fn
from text_encoding import (
    setup_tokenizers,
    load_text_encoders,
    resize_text_encoder_embeddings,
    encode_prompt,
    compute_text_embeddings,
    tokenize_prompt,
)
from utils import (
    setup_logging,
    setup_memory_optimizations,
    log_model_parameters,
    log_hyperparameters,
    validate_training_setup,
    memory_cleanup,
    save_checkpoint_with_memory_management,
    cleanup_checkpoints,
    get_sigmas,
    TrainingMetrics,
    print_training_summary,
    # Add the advanced functions
    AdvancedFlowMatchingLoss,
    compute_advanced_loss_weighting,
    compute_rectified_flow_target,
    apply_advanced_noise_interpolation,
)
from validation import log_validation

# Add schema validation function
def validate_schema_configuration(args):
    """Validate that schema configuration is properly loaded"""
    # Use regular Python logging instead of accelerate logger
    import logging
    print("=== SCHEMA VALIDATION ===")
    print(f"Selected schema: {args.param_schema}")
    print(f"Numeric keys ({len(args.numeric_keys)}): {args.numeric_keys}")
    print(f"Categorical keys ({len(args.categorical_keys)}): {args.categorical_keys}")
    print(f"Categories vocab: {args.categories_vocab}")
    print(f"Tokens mapping: {args.param_tokens_by_key}")
   
    # Expected parameter counts per schema
    expected_counts = {
        "UHCS": {"numeric": 3, "categorical": 2},
        "Aachen": {"numeric": 2, "categorical": 3},
    }
   
    if args.param_schema in expected_counts:
        expected = expected_counts[args.param_schema]
        if len(args.numeric_keys) != expected["numeric"]:
            raise ValueError(f"Schema {args.param_schema} should have {expected['numeric']} numeric keys, got {len(args.numeric_keys)}")
        if len(args.categorical_keys) != expected["categorical"]:
            raise ValueError(f"Schema {args.param_schema} should have {expected['categorical']} categorical keys, got {len(args.categorical_keys)}")
   
    print("Schema validation passed!")
    print("=" * 50)


def _compute_conditioning_coverage(train_dataset, numeric_keys, categorical_vocab):
    """Compute per-key availability ratios from extracted dataset parameters."""
    total = max(1, len(getattr(train_dataset, "params", [])))
    numeric_coverage = {}
    categorical_coverage = {}

    for k in numeric_keys:
        present = sum(1 for p in train_dataset.params if p.get(k, None) is not None)
        numeric_coverage[k] = present / total

    for k, vocab in categorical_vocab.items():
        allowed = set(vocab or [])
        present = sum(1 for p in train_dataset.params if p.get(k, None) in allowed)
        categorical_coverage[k] = present / total

    return numeric_coverage, categorical_coverage


def _resolve_effective_training_mode(args, train_dataset):
    """
    Resolve effective training behavior for:
    - full_text   : text + numeric + categorical conditioning
    - text_only   : text only (no numeric/categorical conditioning)
    - params_only : numeric + categorical conditioning with minimal text
    - auto        : promote to full_text only when per-key coverage is sufficient
    """
    numeric_coverage, categorical_coverage = _compute_conditioning_coverage(
        train_dataset, args.numeric_keys, args.categories_vocab
    )
    threshold = float(getattr(args, "conditioning_presence_threshold", 0.5))

    if args.conditioning_mode == "auto":
        full_numeric = all(v >= threshold for v in numeric_coverage.values())
        full_categorical = all(v >= threshold for v in categorical_coverage.values())
        effective_mode = "full_text" if (full_numeric and full_categorical) else "text_only"
    else:
        effective_mode = args.conditioning_mode

    enable_numeric = effective_mode in {"full_text", "params_only"}
    enable_categorical = effective_mode in {"full_text", "params_only"}

    # Auto default for text encoder training unless user explicitly overrides.
    if args.train_text_encoder is None:
        args.train_text_encoder = effective_mode in {"full_text", "text_only"}

    args.effective_conditioning_mode = effective_mode
    args.enable_parameter_conditioning = enable_numeric
    args.enable_categorical_conditioning = enable_categorical

    logger.info(
        "Conditioning mode resolved: requested=%s effective=%s threshold=%.2f",
        args.conditioning_mode,
        effective_mode,
        threshold,
    )
    logger.info("Numeric coverage: %s", numeric_coverage)
    logger.info("Categorical coverage: %s", categorical_coverage)
    logger.info(
        "Effective flags -> train_text_encoder=%s, parameter_conditioning=%s, categorical_conditioning=%s",
        args.train_text_encoder,
        enable_numeric,
        enable_categorical,
    )

# Will fail if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.31.0.dev0")

logger = get_logger(__name__)


def import_model_class_from_model_name_or_path(
    pretrained_model_name_or_path: str, revision: str, subfolder: str = "text_encoder"
):
    """Import the appropriate model class from the pretrained model"""
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path, subfolder=subfolder, revision=revision
    )
    model_class = text_encoder_config.architectures[0]

    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel
        return CLIPTextModel
    elif model_class == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection
        return CLIPTextModelWithProjection
    elif model_class == "T5EncoderModel":
        from transformers import T5EncoderModel
        return T5EncoderModel
    else:
        raise ValueError(f"{model_class} is not supported.")


def save_model_card(
    repo_id: str,
    images=None,
    base_model: str = None,
    instance_prompt: str = None,
    validation_prompt: str = None,
    train_text_encoder: bool = False,
    repo_folder: str = None,
):
    """Save model card with training information"""
    img_str = ""
    if images is not None:
        for i, image in enumerate(images):
            image.save(os.path.join(repo_folder, f"image_{i}.png"))
            img_str += f"![img_{i}](./image_{i}.png)\n"

    model_description = f"""
# DreamBooth LoRA - {repo_id}

<Gallery />

## Model description

This is a DreamBooth LoRA adaptation of {base_model} trained with parameter conditioning for microstructure generation.

The model was trained using DreamBooth LoRA with:
- **Base model**: {base_model}
- **Instance prompt**: {instance_prompt}
- **Validation prompt**: {validation_prompt}
- **Text encoder training**: {train_text_encoder}

## Parameter Conditioning

This model supports conditioning on:
- Temperature (°C)
- Time (minutes)
- Magnification
- Cooling type (AC, FC, Q, 650-1H)
- Microstructure type (Network, Pearlite, etc.)

## Usage

```python
from diffusers import StableDiffusion3Pipeline
import torch

pipeline = StableDiffusion3Pipeline.from_pretrained(
    "{base_model}",
    torch_dtype=torch.float16,
)
pipeline.load_lora_weights("{repo_id}")

# Generate with parameter conditioning
prompt = "microstructure <proc_temp> <proc_time> <proc_mag> <cooling_type> <micro_type>"
image = pipeline(prompt).images[0]
```

## Training details

Trained with the DreamBooth LoRA technique using parameter-conditioned prompts.

{img_str}
"""

    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="creativeml-openrail-m",
        base_model=base_model,
        model_description=model_description,
        inference=True,
    )
    tags = [
        "stable-diffusion-3",
        "stable-diffusion-3-diffusers",
        "text-to-image",
        "diffusers",
        "dreambooth",
        "lora",
        "parameter-conditioning",
        "microstructure",
    ]
    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def main(args):
    """Main training function"""
    
    # FIXED: Remove manual GPU assignment - let Accelerator handle it properly
    # Don't manually set torch.cuda.set_device() as it interferes with Accelerator
    
    # Setup logging directory first
    logging_dir = Path(args.output_dir, args.logging_dir)
    
    # Setup logging with proper directory
    setup_logging(logging_dir)

    # Add validation
    validate_schema_configuration(args)
    
    # Validate arguments
    validate_training_setup(args)
    
    # Setup memory optimizations
    setup_memory_optimizations()

    
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )
    
    logging_dir = Path(args.output_dir, args.logging_dir)
    log_hyperparameters(args, logging_dir)

    # FIXED: Use original DreamBooth accelerator configuration for better compatibility
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    # DDP stability: this model graph is static per step, and enabling static_graph avoids
    # "Expected to mark a variable ready only once" errors seen in multi-GPU backward.
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=False, static_graph=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )
    
    # FIXED: Proper GPU logging after Accelerator initialization
    if torch.cuda.is_available():
        logical = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(logical)
        total_memory = torch.cuda.get_device_properties(logical).total_memory / 1024**3
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        phys = visible.split(",") if visible else []
        phys_id = phys[logical] if logical < len(phys) and phys and phys[0] != "" else logical
        logger.info(
            f"[GPU INFO] process_index={accelerator.process_index} "
            f"local_rank={os.environ.get('LOCAL_RANK','0')} "
            f"-> logical cuda:{logical} -> physical GPU {phys_id} | {device_name} ({total_memory:.1f}GB)"
        )

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
        if args.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # Generate class images if prior preservation is enabled.
    if args.with_prior_preservation:
        class_images_dir = Path(args.class_data_dir)
        if not class_images_dir.exists():
            class_images_dir.mkdir(parents=True)
        cur_class_images = len(list(class_images_dir.iterdir()))

        if cur_class_images < args.num_class_images:
            # FIXED: Use original DreamBooth dtype detection logic
            has_supported_fp16_accelerator = torch.cuda.is_available() or torch.backends.mps.is_available()
            torch_dtype = torch.float16 if has_supported_fp16_accelerator else torch.float32
            if args.prior_generation_precision == "fp32":
                torch_dtype = torch.float32
            elif args.prior_generation_precision == "fp16":
                torch_dtype = torch.float16
            elif args.prior_generation_precision == "bf16":
                torch_dtype = torch.bfloat16
                
            pipeline = StableDiffusion3Pipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=torch_dtype,
                revision=args.revision,
                variant=args.variant,
            )
            pipeline.set_progress_bar_config(disable=True)

            num_new_images = args.num_class_images - cur_class_images
            logger.info(f"Number of class images to sample: {num_new_images}.")

            sample_dataset = PromptDataset(args.class_prompt, num_new_images)
            sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=args.sample_batch_size)

            sample_dataloader = accelerator.prepare(sample_dataloader)
            pipeline.to(accelerator.device)

            for example in tqdm(
                sample_dataloader, desc="Generating class images", disable=not accelerator.is_local_main_process
            ):
                images = pipeline(example["prompt"]).images

                for i, image in enumerate(images):
                    hash_image = insecure_hashlib.sha1(image.tobytes()).hexdigest()
                    image_filename = class_images_dir / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                    image.save(image_filename)

            del pipeline
            free_memory()

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name,
                exist_ok=True,
            ).repo_id

    # FIXED: Pass schema-aware tokens to tokenizer setup
    tokenizer_one, tokenizer_two, tokenizer_three, num_added_one, num_added_two = setup_tokenizers(
        args.pretrained_model_name_or_path, 
        revision=args.revision,
        tokens_by_key=args.param_tokens_by_key  # CRITICAL FIX: Pass schema tokens
    )

    # Import text encoder classes
    text_encoder_cls_one = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision
    )
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_2"
    )
    text_encoder_cls_three = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_3"
    )

    # Load scheduler and models
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)
    
    text_encoder_one, text_encoder_two, text_encoder_three = load_text_encoders(
        text_encoder_cls_one, text_encoder_cls_two, text_encoder_cls_three,
        args.pretrained_model_name_or_path, revision=args.revision, variant=args.variant
    )
    
    # Resize text encoder embeddings
    resize_text_encoder_embeddings(
        [text_encoder_one, text_encoder_two], 
        [num_added_one, num_added_two]
    )
        
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    transformer = SD3Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, 
        subfolder="transformer", 
        revision=args.revision, 
        variant=args.variant
    )

    # Set all models to non-trainable initially
    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    text_encoder_three.requires_grad_(False)

    # FIXED: Use original DreamBooth weight dtype logic and VAE handling
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # CRITICAL FIX: Handle MPS bfloat16 incompatibility like original
    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    # CRITICAL FIX: VAE should stay in float32 for stability, like original DreamBooth
    vae.to(accelerator.device, dtype=torch.float32)  # Keep VAE in fp32
    transformer.to(accelerator.device, dtype=weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)
    text_encoder_three.to(accelerator.device, dtype=weight_dtype)

    # Initialize parameter encoders with proper dimension detection
    # Infer hidden sizes from the loaded text encoders (safer than hard-coding)
    clip_l_dim = getattr(text_encoder_one.config, "hidden_size", 768)
    if clip_l_dim is None and hasattr(text_encoder_one, "text_model"):
        clip_l_dim = text_encoder_one.text_model.config.hidden_size

    clip_g_dim = getattr(text_encoder_two.config, "hidden_size", 1280)
    if clip_g_dim is None and hasattr(text_encoder_two, "text_model"):
        clip_g_dim = text_encoder_two.text_model.config.hidden_size

    # FIXED: Ensure dimensions match the expected text encoder sizes
    logger.info(f"Detected text encoder dimensions: clip_l={clip_l_dim}, clip_g={clip_g_dim}")
    
    # Create output dimensions dict for parameter encoders
    param_encoder_dims = {"clip_l": clip_l_dim, "clip_g": clip_g_dim}

    # CRITICAL FIX: Use schema-aware parameter counts
    numeric_encoder = NumericEncoder(
        n_params=len(args.numeric_keys),
        param_order=args.numeric_keys,
        out_dims=param_encoder_dims
    ).to(accelerator.device, dtype=weight_dtype)

    # CRITICAL FIX: Use schema-aware categorical encoder
    categorical_encoder = CategoricalEncoder(
        categories=args.categories_vocab,
        out_dims=param_encoder_dims,
        cat_embed_dim=64,
        dropout=0.1,
    ).to(accelerator.device, dtype=weight_dtype)

    # Log model parameters before LoRA
    logger.info("=== Model Parameters BEFORE LoRA ===")
    log_model_parameters(
        transformer=transformer,
        text_encoder_one=text_encoder_one,
        text_encoder_two=text_encoder_two, 
        text_encoder_three=text_encoder_three,
        numeric_encoder=numeric_encoder,
        categorical_encoder=categorical_encoder,  # CRITICAL FIX: Add categorical encoder
        vae=vae,
    )

    # Create dataset with schema-aware configuration
    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_prompt=args.class_prompt,
        class_data_root=args.class_data_dir if args.with_prior_preservation else None,
        class_num=args.num_class_images,
        size=args.resolution,
        repeats=args.repeats,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        # Keep dataset CPU-only for portability and DDP safety.
        vae=None,
        cache_latents=False,
        device="cpu",
        # NEW: Schema-aware parameters
        numeric_keys=args.numeric_keys,
        categories_vocab=args.categories_vocab,
        tokens_by_key=args.param_tokens_by_key,
        params_data_root=args.params_data_dir,
    )

    # Resolve effective mode (auto/full_text/text_only/params_only) after extraction.
    _resolve_effective_training_mode(args, train_dataset)

    # Disable conditioning modules for text-only mode.
    if not args.enable_parameter_conditioning:
        numeric_encoder.requires_grad_(False)
    if not args.enable_categorical_conditioning:
        categorical_encoder.requires_grad_(False)

    # Gradient checkpointing after mode resolution.
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        if args.train_text_encoder:
            text_encoder_one.gradient_checkpointing_enable()
            text_encoder_two.gradient_checkpointing_enable()

    # Update NumericEncoder with dataset statistics  
    numeric_encoder.update_param_stats(train_dataset.param_stats)
    logger.info(f"Updated NumericEncoder with dataset statistics: {train_dataset.param_stats}")

    # Create schema-aware collate function
    from dataset import make_collate_fn
    categorical_keys = list(args.categories_vocab.keys())
    _collate = make_collate_fn(args.numeric_keys, args.categories_vocab)
    
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda examples: _collate(examples, args.with_prior_preservation),
        num_workers=args.dataloader_num_workers,
    )

    # Attach param_stats to CLIP encoders
    for encoder in [text_encoder_one, text_encoder_two]:
        encoder.param_stats = train_dataset.param_stats

    # CORRECTED: Use exact LoRA target modules from original train_dreambooth_lora_sd3.py
    if args.lora_layers is not None:
        target_modules = [layer.strip() for layer in args.lora_layers.split(",")]
    else:
        # EXACT ORIGINAL TARGET MODULES
        target_modules = [
            "attn.add_k_proj",
            "attn.add_q_proj", 
            "attn.add_v_proj",
            "attn.to_add_out",
            "attn.to_k",
            "attn.to_out.0",
            "attn.to_q",
            "attn.to_v",
        ]
    
    if args.lora_blocks is not None:
        target_blocks = [int(block.strip()) for block in args.lora_blocks.split(",")]
        target_modules = [
            f"transformer_blocks.{block}.{module}" for block in target_blocks for module in target_modules
        ]
    
    # CORRECTED: Use exact LoRA configuration from original
    transformer_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=getattr(args, 'lora_dropout', 0.0),  # Add lora_dropout support
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer.add_adapter(transformer_lora_config)
    
    # CORRECTED: Use exact text encoder LoRA config from original
    if args.train_text_encoder:
        text_encoder_one_lora_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            lora_dropout=getattr(args, 'lora_dropout', 0.0),
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # EXACT ORIGINAL
        )
        text_encoder_one.add_adapter(text_encoder_one_lora_config)
        
        text_encoder_two_lora_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            lora_dropout=getattr(args, 'lora_dropout', 0.0),
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # EXACT ORIGINAL
        )
        text_encoder_two.add_adapter(text_encoder_two_lora_config)

    # Log model parameters after LoRA
    logger.info("=== Model Parameters AFTER LoRA ===")
    log_model_parameters(
        transformer=transformer,
        text_encoder_one=text_encoder_one if args.train_text_encoder else None,
        text_encoder_two=text_encoder_two if args.train_text_encoder else None, 
        text_encoder_three=text_encoder_three,
        numeric_encoder=numeric_encoder,
        categorical_encoder=categorical_encoder,  # CRITICAL FIX: Add categorical encoder
        vae=vae,
    )

    # FIXED: Add TF32 acceleration like original (for A100 GPUs)
    if getattr(args, 'allow_tf32', False) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    # FIXED: Add learning rate scaling like original if specified
    if getattr(args, 'scale_lr', False):
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # FIXED: Cast training params to fp32 for stability like original
    from diffusers.training_utils import cast_training_params
    if args.mixed_precision == "fp16":
        models = [transformer]
        if args.train_text_encoder:
            models.extend([text_encoder_one, text_encoder_two])
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models, dtype=torch.float32)

    # Prepare optimizer
    transformer_lora_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    
    if args.train_text_encoder:
        text_encoder_one_lora_parameters = list(filter(lambda p: p.requires_grad, text_encoder_one.parameters()))
        text_encoder_two_lora_parameters = list(filter(lambda p: p.requires_grad, text_encoder_two.parameters()))
        numeric_encoder_parameters = list(filter(lambda p: p.requires_grad, numeric_encoder.parameters()))
        categorical_encoder_parameters = list(filter(lambda p: p.requires_grad, categorical_encoder.parameters()))
        
        # FIXED: Use original DreamBooth parameter grouping with proper weight decay
        transformer_parameters_with_lr = {"params": transformer_lora_parameters, "lr": args.learning_rate}
        text_lora_parameters_one_with_lr = {
            "params": text_encoder_one_lora_parameters,
            "weight_decay": getattr(args, 'adam_weight_decay_text_encoder', args.adam_weight_decay),
            "lr": args.text_encoder_lr if args.text_encoder_lr else args.learning_rate,
        }
        text_lora_parameters_two_with_lr = {
            "params": text_encoder_two_lora_parameters,
            "weight_decay": getattr(args, 'adam_weight_decay_text_encoder', args.adam_weight_decay),
            "lr": args.text_encoder_lr if args.text_encoder_lr else args.learning_rate,
        }
        numeric_categorical_parameters_with_lr = {
            "params": numeric_encoder_parameters + categorical_encoder_parameters, 
            "lr": args.learning_rate
        }
        
        params_to_optimize = [
            transformer_parameters_with_lr,
            text_lora_parameters_one_with_lr,
            text_lora_parameters_two_with_lr,
            numeric_categorical_parameters_with_lr,
        ]
        params_to_optimize = [g for g in params_to_optimize if len(g["params"]) > 0]
        
        # Create flat list for gradient clipping
        all_params = (
            transformer_lora_parameters + 
            text_encoder_one_lora_parameters + 
            text_encoder_two_lora_parameters +
            numeric_encoder_parameters + 
            categorical_encoder_parameters
        )
    else:
        numeric_encoder_parameters = list(filter(lambda p: p.requires_grad, numeric_encoder.parameters()))
        categorical_encoder_parameters = list(filter(lambda p: p.requires_grad, categorical_encoder.parameters()))
        
        transformer_parameters_with_lr = {"params": transformer_lora_parameters, "lr": args.learning_rate}
        numeric_categorical_parameters_with_lr = {
            "params": numeric_encoder_parameters + categorical_encoder_parameters, 
            "lr": args.learning_rate
        }
        params_to_optimize = [transformer_parameters_with_lr, numeric_categorical_parameters_with_lr]
        params_to_optimize = [g for g in params_to_optimize if len(g["params"]) > 0]
        all_params = transformer_lora_parameters + numeric_encoder_parameters + categorical_encoder_parameters

    # Create optimizer
    if args.optimizer.lower() == "adamw":
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
                optimizer_cls = bnb.optim.AdamW8bit
            except ImportError:
                raise ImportError("Please install bitsandbytes to use 8-bit Adam.")
        else:
            optimizer_cls = torch.optim.AdamW
            
        optimizer = optimizer_cls(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )
    else:
        raise ValueError(f"Optimizer {args.optimizer} not supported")

    # Calculate training steps
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # Create learning rate scheduler
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with accelerator
    if args.train_text_encoder:
        (
            transformer,
            text_encoder_one,
            text_encoder_two,
            numeric_encoder,
            categorical_encoder,
            optimizer,
            train_dataloader,
            lr_scheduler,
        ) = accelerator.prepare(
            transformer,
            text_encoder_one,
            text_encoder_two,
            numeric_encoder,
            categorical_encoder,
            optimizer,
            train_dataloader,
            lr_scheduler,
        )
    else:
        (
            transformer,
            numeric_encoder,
            categorical_encoder,
            optimizer,
            train_dataloader,
            lr_scheduler,
        ) = accelerator.prepare(
            transformer,
            numeric_encoder,
            categorical_encoder,
            optimizer,
            train_dataloader,
            lr_scheduler,
        )
        
    # Recalculate training steps after preparation
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # # Initialize trackers
    # # if accelerator.is_main_process:
    # if accelerator.is_main_process and args.report_to != "none":
    #     tracker_config = dict(vars(args))
    #     accelerator.init_trackers("dreambooth-lora-sd3", config=tracker_config)

    # Training metrics
    training_metrics = TrainingMetrics()
    
    # Training loop
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0

    # Resume from checkpoint if specified
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # FIXED: Add sigma function like original DreamBooth
    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    # FIXED: Store VAE config for efficiency like original
    vae_config_shift_factor = vae.config.shift_factor
    vae_config_scaling_factor = vae.config.scaling_factor

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        if args.train_text_encoder:
            text_encoder_one.train()
            text_encoder_two.train()
            
            # FIXED: Enable embeddings gradient for gradient checkpointing like original
            accelerator.unwrap_model(text_encoder_one).text_model.embeddings.requires_grad_(True)
            accelerator.unwrap_model(text_encoder_two).text_model.embeddings.requires_grad_(True)
            
        if args.enable_parameter_conditioning:
            numeric_encoder.train()
        else:
            numeric_encoder.eval()
        if args.enable_categorical_conditioning:
            categorical_encoder.train()
        else:
            categorical_encoder.eval()

        for step, batch in enumerate(train_dataloader):
            # FIXED: Use original DreamBooth accumulation pattern
            models_to_accumulate = [transformer]
            if args.train_text_encoder:
                models_to_accumulate.extend([text_encoder_one, text_encoder_two])
            
            with accelerator.accumulate(models_to_accumulate):
                # Get latents
                if args.cache_latents and "instance_latents" in batch:
                    model_input = batch["instance_latents"]
                else:
                    pixel_values = batch["pixel_values"]
                    # CRITICAL FIX: Use proper VAE dtype handling like original
                    pixel_values = pixel_values.to(device=accelerator.device, dtype=vae.dtype, non_blocking=True)
                    model_input = vae.encode(pixel_values).latent_dist.sample()

                # FIXED: Use original VAE scaling
                model_input = (model_input - vae_config_shift_factor) * vae_config_scaling_factor
                latents = model_input.to(dtype=weight_dtype)

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                # Sample a random timestep for each image - using original approach
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=latents.device)

                # FIXED: Use original sigma calculation 
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                
                # Add noise according to flow matching: zt = (1 - texp) * x + texp * z1
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
                
                # Enhanced prompt encoding with parameter conditioning
                prompts = batch["instance_prompt"]
                numerical_params = batch["numerical_params"]
                categorical_params = batch["categorical_params"]

                # params_only: remove rich caption semantics and keep identifier + tokens.
                if args.effective_conditioning_mode == "params_only":
                    mode_prompts = []
                    for n_params, c_params in zip(numerical_params, categorical_params):
                        merged = {}
                        if isinstance(n_params, dict):
                            merged.update(n_params)
                        if isinstance(c_params, dict):
                            merged.update(c_params)
                        mode_prompts.append(
                            train_dataset.prompt_processor.create_default_prompt(args.instance_prompt, merged)
                        )
                    prompts = mode_prompts

                encode_numeric_params = numerical_params if args.enable_parameter_conditioning else None
                encode_categorical_params = categorical_params if args.enable_categorical_conditioning else None
                encode_numeric_encoder = numeric_encoder if args.enable_parameter_conditioning else None
                encode_categorical_encoder = categorical_encoder if args.enable_categorical_conditioning else None
                encode_tokens_by_key = (
                    args.param_tokens_by_key
                    if (args.enable_parameter_conditioning or args.enable_categorical_conditioning)
                    else None
                )
                
                # Enhanced text encoding with parameter conditioning
                prompt_embeds, pooled_prompt_embeds = encode_prompt(
                    text_encoders=[text_encoder_one, text_encoder_two, text_encoder_three],
                    tokenizers=[tokenizer_one, tokenizer_two, tokenizer_three],
                    prompt=prompts,
                    max_sequence_length=args.max_sequence_length,
                    device=accelerator.device,
                    numerical_params=encode_numeric_params,
                    numeric_encoder=encode_numeric_encoder,
                    categorical_params=encode_categorical_params,
                    categorical_encoder=encode_categorical_encoder,
                    # NEW: Schema-aware parameters
                    numeric_keys=args.numeric_keys,
                    categorical_keys=categorical_keys,
                    tokens_by_key=encode_tokens_by_key,
                )

                # Predict the noise residual
                model_pred = transformer(
                    hidden_states=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_prompt_embeds,
                    return_dict=False,
                )[0]

                # Follow: Section 5 of https://arxiv.org/abs/2206.00364.
                # Preconditioning of the model outputs.
                if args.precondition_outputs:
                    model_pred = model_pred * (-sigmas) + noisy_latents

                # Use original weighting computation
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

                # flow matching loss
                if args.precondition_outputs:
                    target = latents
                else:
                    target = noise - latents

                if args.with_prior_preservation:
                    # Chunk the noise and model_pred into two parts and compute the loss on each part separately.
                    model_pred, model_pred_prior = torch.chunk(model_pred, 2, dim=0)
                    target, target_prior = torch.chunk(target, 2, dim=0)
                    weighting, weighting_prior = torch.chunk(weighting, 2, dim=0)

                    # Compute prior loss
                    prior_loss = torch.mean(
                        (weighting_prior.float() * (model_pred_prior.float() - target_prior.float()) ** 2).reshape(
                            target_prior.shape[0], -1
                        ),
                        1,
                    )
                    prior_loss = prior_loss.mean()

                # Compute regular loss.
                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                )
                loss = loss.mean()

                if args.with_prior_preservation:
                    # Add the prior loss to the instance loss.
                    loss = loss + args.prior_loss_weight * prior_loss

                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    # FIXED: Use original gradient clipping approach
                    import itertools
                    params_to_clip = (
                        itertools.chain(
                            transformer_lora_parameters, 
                            text_encoder_one_lora_parameters, 
                            text_encoder_two_lora_parameters,
                            numeric_encoder_parameters,
                            categorical_encoder_parameters
                        )
                        if args.train_text_encoder
                        else itertools.chain(transformer_lora_parameters, numeric_encoder_parameters, categorical_encoder_parameters)
                    )
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Update metrics and logging ONLY when gradients are synchronized
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                
                # Update training metrics
                current_lr = lr_scheduler.get_last_lr()[0]
                training_metrics.update(loss=loss.detach().item(), learning_rate=current_lr)
                
                # Update progress bar with current metrics (CONSOLIDATED HERE)
                logs = {"loss": loss.detach().item(), "lr": current_lr}
                progress_bar.set_postfix(**logs)
                
                # Log metrics to trackers (wandb/tensorboard)
                accelerator.log(logs, step=global_step)

                # Save checkpoint
                save_by_steps = (
                    args.checkpointing_steps is not None
                    and args.checkpointing_steps > 0
                    and global_step % args.checkpointing_steps == 0
                )
                save_by_epochs = False
                if args.checkpointing_epochs is not None and args.checkpointing_epochs > 0:
                    epoch_interval_steps = args.checkpointing_epochs * num_update_steps_per_epoch
                    save_by_epochs = epoch_interval_steps > 0 and global_step % epoch_interval_steps == 0

                if save_by_steps or save_by_epochs:
                    if accelerator.is_main_process:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        os.makedirs(save_path, exist_ok=True)

                        # Optional full state checkpoint for resumable training (heavy).
                        if args.save_full_state_checkpoints:
                            accelerator.save_state(save_path)

                        # Always save lightweight inference artifacts.
                        transformer_lora_layers = get_peft_model_state_dict(
                            accelerator.unwrap_model(transformer)
                        )
                        text_encoder_lora_layers = None
                        text_encoder_2_lora_layers = None
                        if args.train_text_encoder:
                            text_encoder_lora_layers = get_peft_model_state_dict(
                                accelerator.unwrap_model(text_encoder_one)
                            )
                            text_encoder_2_lora_layers = get_peft_model_state_dict(
                                accelerator.unwrap_model(text_encoder_two)
                            )

                        StableDiffusion3Pipeline.save_lora_weights(
                            save_directory=save_path,
                            transformer_lora_layers=transformer_lora_layers,
                            text_encoder_lora_layers=text_encoder_lora_layers,
                            text_encoder_2_lora_layers=text_encoder_2_lora_layers,
                        )

                        # Save parameter encoders
                        unwrapped_num = accelerator.unwrap_model(numeric_encoder)
                        unwrapped_cat = accelerator.unwrap_model(categorical_encoder)
                        torch.save(unwrapped_num.state_dict(), os.path.join(save_path, "numeric_encoder.bin"))
                        torch.save(unwrapped_cat.state_dict(), os.path.join(save_path, "categorical_encoder.bin"))

                        # Save dataset schema metadata for auto-detection
                        schema_metadata = {
                            "numeric_keys": args.numeric_keys,
                            "categories_vocab": args.categories_vocab,
                            "param_tokens_by_key": args.param_tokens_by_key,
                            "dataset_type": getattr(args, "dataset_type", "auto-detected"),
                            "instance_data_dir": args.instance_data_dir,
                            "params_data_dir": getattr(args, "params_data_dir", None),
                            "param_schema": getattr(args, "param_schema", None),
                            "timestamp": time.time(),
                        }
                        with open(os.path.join(save_path, "dataset_schema.json"), "w", encoding="utf-8") as f:
                            json.dump(schema_metadata, f, indent=2)

                        # Keep stats for normalization
                        with open(os.path.join(save_path, "param_stats.json"), "w", encoding="utf-8") as f:
                            json.dump(train_dataset.param_stats, f, indent=2)

                        checkpoint_kind = "full+lightweight" if args.save_full_state_checkpoints else "lightweight"
                        logger.info(f"Saved {checkpoint_kind} checkpoint to {save_path}")

                        # Clean up old checkpoints - pass the limit from args
                        cleanup_checkpoints(args.output_dir, getattr(args, "checkpoints_total_limit", None))

                # Run validation
                if args.validation_prompt is not None and global_step % (args.validation_epochs * num_update_steps_per_epoch) == 0:
                    logger.info("Running validation...")
                    
                    # Create validation pipeline
                    val_pipeline = StableDiffusion3Pipeline.from_pretrained(
                        args.pretrained_model_name_or_path,
                        vae=accelerator.unwrap_model(vae),
                        text_encoder=accelerator.unwrap_model(text_encoder_one),
                        text_encoder_2=accelerator.unwrap_model(text_encoder_two),
                        text_encoder_3=accelerator.unwrap_model(text_encoder_three),
                        transformer=accelerator.unwrap_model(transformer),
                        revision=args.revision,
                        variant=args.variant,
                        torch_dtype=weight_dtype,
                    )
                    
                    validation_images = log_validation(
                        val_pipeline,
                        args,
                        accelerator,
                        {"prompt": args.validation_prompt},
                        epoch,
                        weight_dtype,
                    )
                    
                    del val_pipeline
                    memory_cleanup()

            if global_step >= args.max_train_steps:
                break

    # Save final model
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_path = os.path.join(args.output_dir, "final_checkpoint")
        
        # Save LoRA weights
        transformer_lora_layers = get_peft_model_state_dict(accelerator.unwrap_model(transformer))
        
        text_encoder_lora_layers = None
        text_encoder_2_lora_layers = None
        if args.train_text_encoder:
            text_encoder_lora_layers = get_peft_model_state_dict(accelerator.unwrap_model(text_encoder_one))
            text_encoder_2_lora_layers = get_peft_model_state_dict(accelerator.unwrap_model(text_encoder_two))
        
        StableDiffusion3Pipeline.save_lora_weights(
            save_directory=save_path,
            transformer_lora_layers=transformer_lora_layers,
            text_encoder_lora_layers=text_encoder_lora_layers,
            text_encoder_2_lora_layers=text_encoder_2_lora_layers,
        )
        
        # Save parameter encoders
        torch.save(accelerator.unwrap_model(numeric_encoder).state_dict(), 
                  os.path.join(save_path, "numeric_encoder.bin"))
        torch.save(accelerator.unwrap_model(categorical_encoder).state_dict(), 
                  os.path.join(save_path, "categorical_encoder.bin"))
        
        logger.info(f"Saved final model to {save_path}")

        # Save model card
        if args.push_to_hub:
            save_model_card(
                repo_id,
                images=validation_images if 'validation_images' in locals() else None,
                base_model=args.pretrained_model_name_or_path,
                instance_prompt=args.instance_prompt,
                validation_prompt=args.validation_prompt,
                train_text_encoder=args.train_text_encoder,
                repo_folder=args.output_dir,
            )
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )

    accelerator.end_training()
    
    # Print final training summary
    summary_models = [transformer, text_encoder_one, text_encoder_two, text_encoder_three, vae, numeric_encoder, categorical_encoder]
    total_params = sum(p.numel() for model in summary_models for p in model.parameters())
    trainable_params = sum(
        p.numel()
        for model in [transformer, text_encoder_one, text_encoder_two, numeric_encoder, categorical_encoder]
        for p in model.parameters()
        if p.requires_grad
    )
    print_training_summary(
        args,
        total_params,
        trainable_params,
        len(train_dataset),
        parameter_conditioning_enabled=bool(getattr(args, "enable_parameter_conditioning", True)),
        categorical_conditioning_enabled=bool(getattr(args, "enable_categorical_conditioning", True)),
        conditioning_mode=getattr(args, "effective_conditioning_mode", None),
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
