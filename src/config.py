#!/usr/bin/env python3
"""
Configuration and argument parsing for DreamBooth LoRA training
Contains comprehensive configuration management and validation
"""

import argparse
import copy
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

logger = logging.getLogger(__name__)

# Categories vocabulary for parameter conditioning
CATEGORIES_VOCAB = {
    "cooling_type": ["650-1H", "AC", "FC", "Q"],
    "micro_type": [
        "Network", "Pearlite", "Pearlite and Spheroidite",
        "Pearlite and Widmanstatten", "Spheroidite", "Spheroidite and Widmanstatten"
    ]
}

# --- Parameter schemas (add more entries over time) ---
PARAM_SCHEMAS = {
    # Keep your old dataset as "legacy" if you want to preserve it
    "UHCS": {
        "continuous": [
            {"key": "temperature", "token": "<proc_temp>"},
            {"key": "time",         "token": "<proc_time>"},
            {"key": "magnification","token": "<proc_mag>"},
        ],
        "categorical": {
            "cooling_type": {"values": ["650-1H","AC","FC","Q"], "token": "<cooling_type>"},
            "micro_type":   {"values": [
                "Network","Pearlite","Pearlite and Spheroidite",
                "Pearlite and Widmanstatten","Spheroidite","Spheroidite and Widmanstatten"
            ], "token": "<micro_type>"},
        },
    },

    # === NEW: Aachen dataset ===
    "Aachen": {
        # two continuous conditions: temperature (phase) + distance to edge
        "continuous": [
            {"key": "phase_temp", "token": "<num:phase_temp>"},  # °C
            {"key": "dist_edge",  "token": "<num:dist_edge>"},   # mm
        ],
        # three categorical conditions with explicit vocab sizes
        "categorical": {
            # 9 categories: 1,2,3,5,8,10,11,12,CFB2
            "A_type": {
                "values": ["1","2","3","5","8","10","11","12","CFB2"],
                "token": "<cat:A_type>",
            },
            # 2 categories: Horizontal, Vertical (canonicalize to lowercase)
            "direction": {
                "values": ["horizontal","vertical"],
                "token": "<cat:direction>",
            },
            # 2 categories: perpendicular, tilt (canonicalize to lowercase)
            "angle": {
                "values": ["perpendicular","tilt"],
                "token": "<cat:angle>",
            },
        },
    },
}

def build_param_spec(name: str):
    """Build parameter specification from schema name"""
    if name not in PARAM_SCHEMAS:
        raise ValueError(f"Unknown parameter schema: {name}. Available: {list(PARAM_SCHEMAS.keys())}")
    
    schema = PARAM_SCHEMAS[name]
    numeric_keys = [x["key"] for x in schema["continuous"]]
    cat_vocab = {k: v["values"] for k, v in schema["categorical"].items()}
    tokens = {x["key"]: x["token"] for x in schema["continuous"]}
    tokens.update({k: v["token"] for k, v in schema["categorical"].items()})
    return {
        "numeric_keys": numeric_keys,
        "categorical_keys": list(cat_vocab.keys()),
        "categorical_vocab": cat_vocab,
        "tokens_by_key": tokens,
    }

# REMOVED: No more hardcoded DEFAULT_PARAM_RANGES
# Parameter ranges will be computed dynamically from actual dataset statistics

# Default training configuration
DEFAULT_TRAINING_CONFIG = {
    'learning_rate': 1e-4,
    'text_encoder_lr': 5e-6,
    'train_batch_size': 4,
    'max_train_steps': 1000,
    'gradient_accumulation_steps': 1,
    'rank': 4,
    'resolution': 512,
    'mixed_precision': 'fp16',
    'gradient_checkpointing': True,
    'use_8bit_adam': False,
    'optimizer': 'AdamW',
    'lr_scheduler': 'cosine',
    'lr_warmup_steps': 100,
    'checkpointing_steps': 500,
    'validation_epochs': 50,
    'num_validation_images': 4,
    'seed': 42,
}

# Model configuration
# MODEL_CONFIG = {
#     'numeric_encoder': {
#         'n_params': 3,
#         'embed_dims': {'clip_l': 768, 'clip_g': 1280},
#         'hidden_dim': 1024,
#         'n_heads': 16,
#         'n_layers': 8,
#     },
#     'categorical_encoder': {
#         'categories': CATEGORIES_VOCAB,
#         'embed_dims': {'clip_l': 768, 'clip_g': 1280},
#         'hidden_dim': 512,
#         'n_heads': 8,
#         'dropout': 0.1,
#     },
#     'lora': {
#         'rank': 4,
#         'alpha': 4,
#         'target_modules': [
#             'to_k', 'to_q', 'to_v', 'to_out.0',
#             'proj_in', 'proj_out',
#             'ff.net.0.proj', 'ff.net.2',
#             'context_embedder', 'x_embedder',
#         ],
#     }
# }
MODEL_CONFIG = {
    'numeric_encoder': {
        'n_params': None,  # Will be set dynamically based on schema
        'embed_dims': {'clip_l': 768, 'clip_g': 1280, 't5': 4096},  # Added T5 support
        'hidden_dim': 1024,      # Increased from 1024
        'n_heads': 32,           # Increased from 16 for better attention
        'n_layers': 12,          # Increased from 8 for deeper understanding
        'dropout': 0.15,         # Added dropout for regularization
        'layer_norm': True,      # Added layer normalization
        'residual_connections': True,  # Added residual connections
    },
    'categorical_encoder': {
        'categories': None,      # Will be set dynamically based on schema
        'embed_dims': {'clip_l': 768, 'clip_g': 1280, 't5': 4096},
        'hidden_dim': 1024,      # Increased from 512
        'n_heads': 32,           # Increased from 8
        'n_layers': 12,           # Added depth (was implicit 1 layer)
        'dropout': 0.2,          # Increased from 0.1
        'embedding_dim': 256,    # Added explicit embedding dimension
        'use_positional_encoding': True,  # For sequence-aware encoding
    },
    'lora': {
        'rank': 8,               # Increased from 4 for better capacity
        'alpha': 8,              # Match rank
        'target_modules': [
            'to_k', 'to_q', 'to_v', 'to_out.0',
            'proj_in', 'proj_out',
            'ff.net.0.proj', 'ff.net.2',
            'context_embedder', 'x_embedder',
        ],
        'dropout': 0.1,          # Added LoRA dropout
    }
}


def parse_args(input_args=None):
    """Parse command line arguments with comprehensive validation"""
    parser = argparse.ArgumentParser(
        description="Enhanced DreamBooth LoRA training with parameter conditioning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model and data arguments
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="stabilityai/stable-diffusion-3.5-large",
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files (e.g., fp16)",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The name of the Dataset from HuggingFace hub containing training data.",
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help="A folder containing the training data of instance images.",
    )
    parser.add_argument(
        "--params_data_dir",
        type=str,
        default=None,
        help=(
            "Optional separate folder of caption/condition text files (same basenames as images) "
            "used only for parameter extraction. Useful with text-only prompt datasets."
        ),
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where downloaded models and datasets will be stored.",
    )
    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="The column of the dataset containing the target image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default=None,
        help="The column of the dataset containing the instance prompt for each image",
    )
    parser.add_argument(
        "--repeats", 
        type=int, 
        default=1, 
        help="How many times to repeat the training data."
    )
    
    # Class and prompt arguments
    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default="microstructure",
        help="The prompt with identifier specifying the instance.",
    )
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Maximum sequence length to use with the T5 text encoder",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt used during validation to verify model learning.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images to generate during validation.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help="Run validation every X epochs.",
    )
    
    # LoRA arguments
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help=("The dimension of the LoRA update matrices."),
    )

    # CORRECTED: Add missing lora_dropout argument from original
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="Dropout probability for LoRA layers")

    parser.add_argument(
        "--lora_layers",
        type=str,
        default=None,
        help="Comma-separated list of transformer layers to apply LoRA to.",
    )
    parser.add_argument(
        "--lora_blocks",
        type=str,
        default=None,
        help="Comma-separated list of transformer blocks to apply LoRA to.",
    )
    
    # Prior preservation arguments
    parser.add_argument(
        "--with_prior_preservation",
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument(
        "--prior_loss_weight", 
        type=float, 
        default=1.0, 
        help="Weight of prior preservation loss."
    )
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help="Minimal class images for prior preservation loss.",
    )
    
    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="The output directory where model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None, 
        help="A seed for reproducible training."
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="The resolution for input images.",
    )
    parser.add_argument(
        "--center_crop",
        action="store_true",
        default=True,
        help="Whether to center crop input images to the resolution.",
    )
    parser.add_argument(
        "--no_center_crop",
        action="store_false",
        dest="center_crop",
        help="Disable center crop and use random crop behavior from the dataset transform.",
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        default=False,
        help="Whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_text_encoder",
        dest="train_text_encoder",
        action="store_true",
        help="Force-enable text encoder LoRA training.",
    )
    parser.add_argument(
        "--no_train_text_encoder",
        dest="train_text_encoder",
        action="store_false",
        help="Force-disable text encoder LoRA training.",
    )
    parser.set_defaults(train_text_encoder=None)
    parser.add_argument(
        "--train_batch_size", 
        type=int, 
        default=4, 
        help="Batch size for training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", 
        type=int, 
        default=4, 
        help="Batch size for sampling images."
    )
    parser.add_argument(
        "--num_train_epochs", 
        type=int, 
        default=1
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save a checkpoint every X updates.",
    )
    parser.add_argument(
        "--checkpointing_epochs",
        type=int,
        default=None,
        help="Optional epoch interval for checkpointing (e.g., 20 saves every 20 epochs).",
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,  # Changed from 5 to None to keep all checkpoints by default
        help="Max number of checkpoints to store. Set to None to keep all checkpoints.",
    )
    parser.add_argument(
        "--save_full_state_checkpoints",
        action="store_true",
        help=(
            "Save full accelerator state for checkpoints (heavy, resumable). "
            "If not set, checkpoints are lightweight inference checkpoints only."
        ),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether to use gradient checkpointing to save memory.",
    )
    
    # Optimizer arguments
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate to use.",
    )
    parser.add_argument(
        "--text_encoder_lr",
        type=float,
        default=5e-6,
        help="Text encoder learning rate to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
        help="The scheduler type to use.",
    )
    parser.add_argument(
        "--lr_warmup_steps", 
        type=int, 
        default=100, 
        help="Number of steps for warmup in lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument(
        "--lr_power", 
        type=float, 
        default=1.0, 
        help="Power factor of polynomial scheduler."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=8,
        help="Number of subprocesses to use for data loading.",
    )
    
    # Loss weighting arguments
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="logit_normal",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap"],
        help="Weighting scheme for loss computation.",
    )
    parser.add_argument(
        "--logit_mean", 
        type=float, 
        default=0.0, 
        help="Mean for logit_normal weighting scheme."
    )
    parser.add_argument(
        "--logit_std", 
        type=float, 
        default=1.0, 
        help="Std for logit_normal weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme.",
    )
    parser.add_argument(
        "--precondition_outputs",
        type=int,
        default=1,
        help="Flag for preconditioning model outputs as in EDM.",
    )
    
    # Optimizer type and parameters
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        choices=["AdamW", "prodigy"],
        help="The optimizer type to use.",
    )
    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether to use 8-bit Adam from bitsandbytes.",
    )
    parser.add_argument(
        "--adam_beta1", 
        type=float, 
        default=0.9, 
        help="Beta1 parameter for Adam optimizers."
    )
    parser.add_argument(
        "--adam_beta2", 
        type=float, 
        default=0.999, 
        help="Beta2 parameter for Adam optimizers."
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="Beta3 coefficient for Prodigy optimizer.",
    )
    parser.add_argument(
        "--prodigy_decouple", 
        action="store_true",
        default=True, 
        help="Use AdamW style decoupled weight decay"
    )
    parser.add_argument(
        "--no_prodigy_decouple",
        action="store_false",
        dest="prodigy_decouple",
        help="Disable AdamW-style decoupled weight decay for Prodigy.",
    )
    parser.add_argument(
        "--adam_weight_decay", 
        type=float, 
        default=1e-04, 
        help="Weight decay for unet params"
    )
    parser.add_argument(
        "--adam_weight_decay_text_encoder", 
        type=float, 
        default=1e-03, 
        help="Weight decay for text_encoder"
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for Adam optimizers.",
    )
    parser.add_argument(
        "--prodigy_use_bias_correction",
        action="store_true",
        default=True,
        help="Turn on Adam's bias correction for Prodigy.",
    )
    parser.add_argument(
        "--no_prodigy_use_bias_correction",
        action="store_false",
        dest="prodigy_use_bias_correction",
        help="Disable Adam-style bias correction for Prodigy.",
    )
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        action="store_true",
        default=True,
        help="Remove lr from denominator of D estimate during warm-up for Prodigy.",
    )
    parser.add_argument(
        "--no_prodigy_safeguard_warmup",
        action="store_false",
        dest="prodigy_safeguard_warmup",
        help="Disable Prodigy warmup safeguard behavior.",
    )
    parser.add_argument(
        "--max_grad_norm", 
        default=1.0, 
        type=float, 
        help="Max gradient norm."
    )
    
    # Hub and logging arguments
    parser.add_argument(
        "--push_to_hub", 
        action="store_true", 
        help="Whether to push the model to the Hub."
    )
    parser.add_argument(
        "--hub_token", 
        type=str, 
        default=None, 
        help="Token to use to push to the Model Hub."
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="Name of the repository to keep in sync with local output_dir.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard log directory.",
    )
    
    # System arguments
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help="Whether to allow TF32 on Ampere GPUs.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic torch operations where possible (slower but reproducible).",
    )
    parser.add_argument(
        "--cache_latents",
        action="store_true",
        default=False,
        help="Cache the VAE latents",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help="Integration to report results and logs to.",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Whether to use mixed precision.",
    )
    parser.add_argument(
        "--upcast_before_saving",
        action="store_true",
        default=False,
        help="Whether to upcast trained layers to float32 before saving.",
    )
    parser.add_argument(
        "--prior_generation_precision",
        type=str,
        default=None,
        choices=["no", "fp32", "fp16", "bf16"],
        help="Choose prior generation precision.",
    )
    parser.add_argument(
        "--local_rank", 
        type=int, 
        default=-1, 
        help="For distributed training: local_rank"
    )
    
    # Parameter schema argument
    parser.add_argument(
        "--param_schema",
        type=str,
        default="Aachen",
        choices=list(PARAM_SCHEMAS.keys()),
        help="Which parameter schema to use (controls keys/tokens/vocabs).",
    )
    parser.add_argument(
        "--conditioning_mode",
        type=str,
        default="auto",
        choices=["auto", "full_text", "text_only", "params_only"],
        help=(
            "Conditioning strategy: "
            "'full_text' uses text + numeric + categorical, "
            "'text_only' disables numeric/categorical conditioning, "
            "'params_only' uses only numeric/categorical tokens with minimal text, "
            "'auto' chooses full_text only when parameter coverage is sufficient."
        ),
    )
    parser.add_argument(
        "--conditioning_presence_threshold",
        type=float,
        default=0.5,
        help=(
            "In auto mode, minimum per-key coverage ratio required to enable full_text conditioning. "
            "Example: 0.5 means at least 50%% of samples must contain each key."
        ),
    )

    # Parse arguments
    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    # Attach schema specification to args
    spec = build_param_spec(args.param_schema)
    args.numeric_keys = spec["numeric_keys"]
    args.categorical_keys = spec["categorical_keys"]
    args.categories_vocab = spec["categorical_vocab"]
    args.param_tokens_by_key = spec["tokens_by_key"]

    # Validation
    validate_config(args)
    
    return args


def validate_config(args):
    """Validate configuration arguments"""
    errors = []
    warnings = []

    # Required arguments validation
    if args.dataset_name is None and args.instance_data_dir is None:
        errors.append("Specify either --dataset_name or --instance_data_dir")

    if args.dataset_name is not None and args.instance_data_dir is not None:
        errors.append("Specify only one of --dataset_name or --instance_data_dir")

    # Check instance data directory exists
    if args.instance_data_dir and not os.path.exists(args.instance_data_dir):
        errors.append(f"Instance data directory does not exist: {args.instance_data_dir}")
    if args.params_data_dir and not os.path.exists(args.params_data_dir):
        errors.append(f"Params data directory does not exist: {args.params_data_dir}")

    # Prior preservation validation
    if args.with_prior_preservation:
        if args.class_data_dir is None:
            errors.append("--class_data_dir must be specified when using --with_prior_preservation")
        if args.class_prompt is None:
            errors.append("--class_prompt must be specified when using --with_prior_preservation")
    
    # Local rank validation
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # Training configuration warnings
    if args.train_batch_size > 8:
        warnings.append("Large batch size detected. Consider reducing if encountering OOM errors.")
    
    if args.gradient_accumulation_steps > 8:
        warnings.append("Large gradient accumulation steps. This may slow down training.")
    
    if args.max_train_steps and args.max_train_steps < 100:
        warnings.append("Very few training steps. Model may not converge properly.")

    # Memory-related warnings
    if args.resolution > 1024:
        warnings.append("High resolution training requires significant GPU memory.")
    
    if args.train_text_encoder and args.mixed_precision == "no":
        warnings.append("Training text encoders without mixed precision may require more memory.")

    # Learning rate validation
    if args.learning_rate > 1e-3:
        warnings.append("Very high learning rate detected. This may cause training instability.")
    
    if args.text_encoder_lr > args.learning_rate:
        warnings.append("Text encoder learning rate is higher than main learning rate.")

    # Optimizer validation
    if args.optimizer.lower() == "prodigy":
        if args.prodigy_beta3 is None:
            args.prodigy_beta3 = args.adam_beta2 ** 0.5
            logger.info(f"Set prodigy_beta3 to {args.prodigy_beta3}")

    # Output directory creation
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, args.logging_dir), exist_ok=True)

    # Log validation results
    if errors:
        for error in errors:
            logger.error(f"Configuration error: {error}")
        raise ValueError("Configuration validation failed")
    
    if warnings:
        for warning in warnings:
            logger.warning(f"Configuration warning: {warning}")
    
    logger.info("Configuration validation passed")


def get_model_config(args=None):
    """Get model configuration with optional overrides"""
    # Use deep copy so runtime overrides never mutate global defaults.
    config = copy.deepcopy(MODEL_CONFIG)
    
    if args:
        # Override with command line arguments
        if hasattr(args, 'rank'):
            config['lora']['rank'] = args.rank
            config['lora']['alpha'] = args.rank
        
        # Update numeric encoder config
        if hasattr(args, 'resolution'):
            # Adjust model complexity based on resolution
            if args.resolution >= 1024:
                config['numeric_encoder']['hidden_dim'] = 1536
                config['numeric_encoder']['n_layers'] = 12
            elif args.resolution >= 768:
                config['numeric_encoder']['hidden_dim'] = 1280
                config['numeric_encoder']['n_layers'] = 10
    
    return config

# NEW: Added function here
def update_model_config_for_schema(config, param_schema_name):
    """Update model config based on parameter schema"""
    spec = build_param_spec(param_schema_name)
   
    # Update numeric encoder
    config['numeric_encoder']['n_params'] = len(spec['numeric_keys'])
   
    # Update categorical encoder
    config['categorical_encoder']['categories'] = spec['categorical_vocab']
   
    # Adjust model complexity based on parameter count
    total_params = len(spec['numeric_keys']) + len(spec['categorical_keys'])
   
    if total_params >= 7: # Complex schema (like Aachen: 2+3+2=7)
        config['numeric_encoder']['hidden_dim'] = 2048
        config['numeric_encoder']['n_layers'] = 12
        config['categorical_encoder']['hidden_dim'] = 1024
        config['categorical_encoder']['n_layers'] = 8
    elif total_params >= 5: # Medium schema
        config['numeric_encoder']['hidden_dim'] = 1536
        config['numeric_encoder']['n_layers'] = 10
        config['categorical_encoder']['hidden_dim'] = 768
        config['categorical_encoder']['n_layers'] = 6
    else: # Simple schema (UHCS: 3+2=5)
        config['numeric_encoder']['hidden_dim'] = 1024
        config['numeric_encoder']['n_layers'] = 8
        config['categorical_encoder']['hidden_dim'] = 512
        config['categorical_encoder']['n_layers'] = 4
   
    return config

def get_training_config(args=None):
    """Get training configuration with optional overrides"""
    config = DEFAULT_TRAINING_CONFIG.copy()
    
    if args:
        # Override with command line arguments
        for key in config.keys():
            if hasattr(args, key):
                config[key] = getattr(args, key)
    
    return config


def setup_directories(args):
    """Setup required directories for training"""
    directories = [
        args.output_dir,
        os.path.join(args.output_dir, args.logging_dir),
        os.path.join(args.output_dir, "checkpoints"),
        os.path.join(args.output_dir, "samples"),
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.debug(f"Created directory: {directory}")


def print_config_summary(args):
    """Print a summary of the configuration"""
    logger.info("=" * 60)
    logger.info("TRAINING CONFIGURATION SUMMARY")
    logger.info("=" * 60)
    
    logger.info(f"Model: {args.pretrained_model_name_or_path}")
    logger.info(f"Instance data: {args.instance_data_dir}")
    if args.params_data_dir:
        logger.info(f"Params data: {args.params_data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Resolution: {args.resolution}")
    logger.info(f"Batch size: {args.train_batch_size}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Max steps: {args.max_train_steps}")
    logger.info(f"LoRA rank: {args.rank}")
    logger.info(f"Mixed precision: {args.mixed_precision}")
    logger.info(f"Train text encoder: {args.train_text_encoder}")
    logger.info(f"Prior preservation: {args.with_prior_preservation}")
    
    if args.with_prior_preservation:
        logger.info(f"Class data: {args.class_data_dir}")
        logger.info(f"Prior loss weight: {args.prior_loss_weight}")
    
    logger.info("=" * 60)


def save_config(args, output_path):
    """Save configuration to file"""
    config_dict = vars(args)
    
    import json
    with open(output_path, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)
    
    logger.info(f"Configuration saved to {output_path}")


# Utility functions for configuration management
def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """Merge two configuration dictionaries"""
    result = base_config.copy()
    
    for key, value in override_config.items():
        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


def validate_paths(args):
    """Validate all file and directory paths in configuration"""
    paths_to_check = []
    
    if args.instance_data_dir:
        paths_to_check.append(("instance_data_dir", args.instance_data_dir))
    if args.params_data_dir:
        paths_to_check.append(("params_data_dir", args.params_data_dir))
    
    if args.class_data_dir:
        paths_to_check.append(("class_data_dir", args.class_data_dir))
    
    if args.resume_from_checkpoint:
        paths_to_check.append(("resume_from_checkpoint", args.resume_from_checkpoint))
    
    missing_paths = []
    for name, path in paths_to_check:
        if not os.path.exists(path):
            missing_paths.append(f"{name}: {path}")
    
    if missing_paths:
        logger.error("Missing paths:")
        for path in missing_paths:
            logger.error(f"  - {path}")
        return False
    
    return True


def get_device_config():
    """Get device configuration information"""
    import torch
    
    config = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'cuda_current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
    }
    
    if torch.cuda.is_available():
        # CRITICAL FIX: Use current device instead of hardcoded 0
        current_device = torch.cuda.current_device()
        config['cuda_device_name'] = torch.cuda.get_device_name(current_device)
        config['cuda_memory_total'] = torch.cuda.get_device_properties(current_device).total_memory / 1024**3
    
    return config
