#!/usr/bin/env python3
"""
Portable inference entrypoint for parameter-aware SD3.5 DreamBooth LoRA checkpoints.

Features:
- Loads SD3.5 base model + LoRA weights from a checkpoint directory.
- Loads numeric/categorical encoders saved during training.
- Loads schema from dataset_schema.json when available, otherwise uses --param_schema.
- Supports single prompt inference and batch inference from a directory of .txt condition files.
- Uses schema-aware token insertion and parameter embedding injection.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Avoid tokenizer fork warnings/noise in multi-process contexts.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from diffusers import StableDiffusion3Pipeline
from safetensors.torch import load_file

from config import PARAM_SCHEMAS, build_param_spec
from dataset import ParameterExtractor, PromptProcessor
from models import CategoricalEncoder, NumericEncoder
from text_encoding import encode_prompt, setup_tokenizers

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate images with parameter-aware SD3.5 DreamBooth LoRA checkpoint"
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="stabilityai/stable-diffusion-3.5-large",
        help="Base SD3.5 model path or HF model id",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Directory containing LoRA weights and parameter encoders",
    )
    parser.add_argument(
        "--schema_file",
        type=str,
        default=None,
        help="Optional schema JSON path (default: <checkpoint_dir>/dataset_schema.json)",
    )
    parser.add_argument(
        "--param_schema",
        type=str,
        default="Aachen",
        choices=list(PARAM_SCHEMAS.keys()),
        help="Fallback schema if schema file is missing",
    )

    # Single prompt mode
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt for generation")
    parser.add_argument(
        "--numeric_params_json",
        type=str,
        default="{}",
        help='JSON object for numeric params, e.g. {"phase_temp":850,"dist_edge":5}',
    )
    parser.add_argument(
        "--categorical_params_json",
        type=str,
        default="{}",
        help='JSON object for categorical params, e.g. {"A_type":"1","direction":"horizontal"}',
    )

    # Batch conditions mode
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory containing .txt condition files for batch generation",
    )
    parser.add_argument(
        "--recursive",
        dest="recursive",
        action="store_true",
        help="Recursively scan input_dir for .txt files (default: enabled)",
    )
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Disable recursive scan and only read top-level .txt files",
    )
    parser.set_defaults(recursive=True)
    parser.add_argument(
        "--max_cases",
        type=int,
        default=5,
        help="Maximum number of condition files to run in batch mode",
    )

    # Generation settings
    parser.add_argument("--num_images", type=int, default=1, help="Images per case")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="Diffusion steps")
    parser.add_argument("--guidance_scale", type=float, default=2.0, help="CFG scale")
    parser.add_argument("--negative_prompt", type=str, default="", help="Negative prompt text")
    parser.add_argument("--height", type=int, default=1024, help="Output image height")
    parser.add_argument("--width", type=int, default=1024, help="Output image width")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--seed_mode",
        type=str,
        default="offset",
        choices=["fixed", "offset", "random"],
        help=(
            "Seed behavior in batch mode: "
            "'fixed' uses the same seed for every case, "
            "'offset' uses seed+case_index, "
            "'random' samples a new seed per case."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["fp16", "bf16", "fp32"],
        help="Computation dtype",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Max sequence length for T5 text encoder",
    )

    # Runtime
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--revision", type=str, default=None, help="Model revision")
    parser.add_argument("--variant", type=str, default=None, help="Model variant")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/inference",
        help="Output directory for generated images",
    )
    parser.add_argument(
        "--cat_embed_dim",
        type=int,
        default=64,
        help="Categorical embedding dim for checkpoint compatibility",
    )
    parser.add_argument(
        "--allow_prompt_only",
        action="store_true",
        help="Allow inference if parameter encoder files are missing",
    )
    parser.add_argument(
        "--save_metadata",
        action="store_true",
        help="Save JSON metadata for each generated case",
    )

    args = parser.parse_args()

    if args.prompt is None and args.input_dir is None:
        parser.error("Provide either --prompt (single mode) or --input_dir (batch mode).")
    if args.prompt is not None and args.input_dir is not None:
        parser.error("Use only one mode at a time: --prompt OR --input_dir.")

    return args


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_json_object(raw: str, arg_name: str) -> Dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {arg_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object")
    return parsed


def pick_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def pick_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "fp32":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float16 if device.type == "cuda" else torch.float32
    if dtype_name == "bf16":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return torch.float32


def build_generator(
    device: torch.device,
    seed: Optional[int],
    seed_mode: str,
    case_index_zero_based: int,
) -> Tuple[Optional[torch.Generator], Optional[int]]:
    if seed is None:
        return None, None

    if seed_mode == "fixed":
        effective_seed = int(seed)
    elif seed_mode == "offset":
        effective_seed = int(seed) + int(case_index_zero_based)
    else:  # random
        effective_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())

    generator = torch.Generator(device=device).manual_seed(effective_seed)
    return generator, effective_seed


def load_schema(
    checkpoint_dir: Path, schema_file: Optional[str], fallback_schema: str
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, str], str]:
    schema_path = Path(schema_file) if schema_file else checkpoint_dir / "dataset_schema.json"

    if schema_path.exists():
        with schema_path.open("r", encoding="utf-8") as f:
            schema = json.load(f)

        numeric_keys = list(schema.get("numeric_keys", []))
        categories_vocab = dict(schema.get("categories_vocab", {}))
        tokens_by_key = dict(schema.get("param_tokens_by_key", {}))

        if numeric_keys and categories_vocab and tokens_by_key:
            return numeric_keys, categories_vocab, tokens_by_key, f"file:{schema_path}"

        logger.warning(
            "Schema file %s is incomplete; falling back to --param_schema=%s",
            schema_path,
            fallback_schema,
        )

    spec = build_param_spec(fallback_schema)
    return spec["numeric_keys"], spec["categorical_vocab"], spec["tokens_by_key"], f"builtin:{fallback_schema}"


def resolve_lora_files(checkpoint_dir: Path) -> List[Path]:
    # Prefer native Diffusers LoRA artifacts first.
    preferred = [
        checkpoint_dir / "pytorch_lora_weights.safetensors",
        checkpoint_dir / "adapter_model.safetensors",
    ]
    for p in preferred:
        if p.exists():
            return [p]

    # Support original project style LoRA files.
    model_single = checkpoint_dir / "model.safetensors"
    if model_single.exists():
        return [model_single]
    model_shards = sorted(checkpoint_dir.glob("model_*.safetensors"))
    if model_shards:
        return model_shards

    # Fallbacks.
    lora_named = sorted(checkpoint_dir.glob("*lora*.safetensors"))
    if lora_named:
        return lora_named
    any_safetensors = sorted(checkpoint_dir.glob("*.safetensors"))
    if any_safetensors:
        return any_safetensors
    return []


def load_and_merge_safetensors(filepaths: List[Path]) -> Dict[str, torch.Tensor]:
    merged: Dict[str, torch.Tensor] = {}
    bad: List[Tuple[str, str]] = []
    for fp in filepaths:
        try:
            merged.update(load_file(str(fp)))
        except Exception as exc:
            bad.append((str(fp), str(exc)))
    if bad and not merged:
        first_path, first_err = bad[0]
        raise RuntimeError(f"No valid LoRA safetensors found. First error: {first_err} ({first_path})")
    if bad:
        logger.warning("Skipped unreadable LoRA shard: %s", bad[0][0])
    return merged


def normalize_peft_keys_to_diffusers(peft_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    # Compatible with original training script's PEFT-style key layout.
    keep_prefix_candidates = (
        "context_embedder",
        "norm_out",
        "pos_embed",
        "proj_out",
        "time_text_embed",
        "transformer_blocks",
    )
    normalized: Dict[str, torch.Tensor] = {}
    for key, value in peft_state.items():
        if "base_layer." in key:
            continue
        if (
            ".lora_A." not in key
            and ".lora_B." not in key
            and ".lora_A.default." not in key
            and ".lora_B.default." not in key
        ):
            continue

        k2 = key.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")
        if not k2.startswith(("transformer.", "text_encoder", "text_encoder_2", "unet", "vae")):
            if k2.startswith(keep_prefix_candidates):
                k2 = "transformer." + k2
        normalized[k2] = value

    if not normalized:
        sample = "\n".join(list(peft_state.keys())[:30])
        raise ValueError(
            "LoRA checkpoint found, but no usable LoRA tensors after normalization.\n"
            "First few original keys:\n" + sample
        )
    return normalized


def maybe_resize_embeddings(
    pipe: StableDiffusion3Pipeline,
    tokenizer_one,
    tokenizer_two,
    num_added_one: int,
    num_added_two: int,
) -> None:
    if num_added_one > 0 and getattr(pipe, "text_encoder", None) is not None:
        try:
            pipe.text_encoder.resize_token_embeddings(len(tokenizer_one), mean_resizing=False)
        except TypeError:
            pipe.text_encoder.resize_token_embeddings(len(tokenizer_one))

    if num_added_two > 0 and getattr(pipe, "text_encoder_2", None) is not None:
        try:
            pipe.text_encoder_2.resize_token_embeddings(len(tokenizer_two), mean_resizing=False)
        except TypeError:
            pipe.text_encoder_2.resize_token_embeddings(len(tokenizer_two))


def load_pipeline_with_lora(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    checkpoint_dir: Path,
) -> StableDiffusion3Pipeline:
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        revision=args.revision,
        variant=args.variant,
        torch_dtype=dtype,
    )

    lora_files = resolve_lora_files(checkpoint_dir)
    if not lora_files:
        raise FileNotFoundError(f"No .safetensors LoRA file found in {checkpoint_dir}")

    # Path 1: native Diffusers LoRA file format
    direct_weight_name = None
    if len(lora_files) == 1:
        maybe_name = lora_files[0].name
        if maybe_name in {"pytorch_lora_weights.safetensors", "adapter_model.safetensors"}:
            direct_weight_name = maybe_name

    loaded = False
    if direct_weight_name is not None:
        try:
            pipe.load_lora_weights(str(checkpoint_dir), weight_name=direct_weight_name)
            loaded = True
        except TypeError:
            # Older API variants
            pipe.load_lora_weights(str(checkpoint_dir), direct_weight_name)
            loaded = True
        except Exception as exc:
            logger.warning("Direct Diffusers LoRA load failed (%s); trying PEFT-style fallback.", exc)

    # Path 2: original project PEFT/model.safetensors format
    if not loaded:
        raw_state = load_and_merge_safetensors(lora_files)
        lora_state = normalize_peft_keys_to_diffusers(raw_state)
        adapter_name = "inference_adapter"
        try:
            pipe.load_lora_weights(lora_state, adapter_name=adapter_name)
            loaded = True
        except TypeError:
            pipe.load_lora_weights(weight_name=None, adapter_name=adapter_name, state_dict=lora_state)
            loaded = True
        except Exception:
            # Last fallback for API variants that accept state dict only.
            pipe.load_lora_weights(lora_state)
            loaded = True

        if loaded and hasattr(pipe, "set_adapters"):
            try:
                pipe.set_adapters(adapter_name)
            except Exception:
                pass

    if not loaded:
        raise RuntimeError(f"Failed to load LoRA weights from {checkpoint_dir}")

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    logger.info("Loaded LoRA weights from %s", checkpoint_dir)
    return pipe


def load_parameter_encoders(
    checkpoint_dir: Path,
    numeric_keys: List[str],
    categories_vocab: Dict[str, List[str]],
    out_dims: Dict[str, int],
    device: torch.device,
    dtype: torch.dtype,
    cat_embed_dim: int,
    allow_prompt_only: bool,
) -> Tuple[Optional[NumericEncoder], Optional[CategoricalEncoder]]:
    numeric_path = checkpoint_dir / "numeric_encoder.bin"
    categorical_path = checkpoint_dir / "categorical_encoder.bin"

    if not numeric_path.exists() or not categorical_path.exists():
        msg = (
            f"Missing parameter encoder files in {checkpoint_dir} "
            f"(numeric_encoder.bin and categorical_encoder.bin required)."
        )
        if allow_prompt_only:
            logger.warning("%s Running in prompt-only mode.", msg)
            return None, None
        raise FileNotFoundError(msg)

    numeric_state = torch.load(numeric_path, map_location="cpu")
    categorical_state = torch.load(categorical_path, map_location="cpu")

    # Infer encoder architecture from checkpoint state for backward compatibility.
    detected_numeric_hidden = None
    for k in ("mlps.clip_l.0.weight", "mlps.clip_g.0.weight"):
        if k in numeric_state and isinstance(numeric_state[k], torch.Tensor) and numeric_state[k].ndim == 2:
            detected_numeric_hidden = int(numeric_state[k].shape[0])
            break

    detected_cat_hidden = None
    for k in ("proj.clip_l.0.weight", "proj.clip_g.0.weight"):
        if k in categorical_state and isinstance(categorical_state[k], torch.Tensor) and categorical_state[k].ndim == 2:
            detected_cat_hidden = int(categorical_state[k].shape[0])
            break

    detected_cat_embed_dim = cat_embed_dim
    for key, tensor in categorical_state.items():
        if key.startswith("embeds.") and key.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            detected_cat_embed_dim = int(tensor.shape[1])
            break

    if detected_cat_embed_dim != cat_embed_dim:
        logger.info(
            "Detected checkpoint categorical embedding dim=%d (overriding --cat_embed_dim=%d)",
            detected_cat_embed_dim,
            cat_embed_dim,
        )

    numeric_encoder = NumericEncoder(
        n_params=len(numeric_keys),
        param_order=numeric_keys,
        out_dims=out_dims,
        hidden=detected_numeric_hidden,
    )
    categorical_encoder = CategoricalEncoder(
        categories=categories_vocab,
        out_dims=out_dims,
        cat_embed_dim=detected_cat_embed_dim,
        hidden_dim=detected_cat_hidden,
    )

    num_info = numeric_encoder.load_state_dict(numeric_state, strict=False)
    cat_info = categorical_encoder.load_state_dict(categorical_state, strict=False)

    if num_info.missing_keys or num_info.unexpected_keys:
        logger.warning(
            "Numeric encoder state load: missing=%d unexpected=%d",
            len(num_info.missing_keys),
            len(num_info.unexpected_keys),
        )
    if cat_info.missing_keys or cat_info.unexpected_keys:
        logger.warning(
            "Categorical encoder state load: missing=%d unexpected=%d",
            len(cat_info.missing_keys),
            len(cat_info.unexpected_keys),
        )

    # Keep parameter encoders in fp32 during inference for numerical stability and
    # to avoid dtype mismatch in custom normalization/MLP paths.
    _ = dtype  # kept in signature for compatibility with caller configuration.
    numeric_encoder = numeric_encoder.to(device=device, dtype=torch.float32).eval()
    categorical_encoder = categorical_encoder.to(device=device, dtype=torch.float32).eval()
    return numeric_encoder, categorical_encoder


def collect_condition_files(input_dir: Path, recursive: bool, max_cases: int) -> List[Path]:
    pattern = "**/*.txt" if recursive else "*.txt"
    files = sorted(input_dir.glob(pattern))
    files = [p for p in files if p.is_file()]

    if max_cases > 0:
        files = files[:max_cases]

    return files


def build_param_batches(
    numeric_keys: List[str],
    categorical_keys: List[str],
    numeric_values: Dict,
    categorical_values: Dict,
    batch_size: int,
) -> Tuple[List[Dict], List[Dict]]:
    numeric_one = {k: numeric_values.get(k, None) for k in numeric_keys}
    categorical_one = {k: categorical_values.get(k, None) for k in categorical_keys}
    return [numeric_one.copy() for _ in range(batch_size)], [categorical_one.copy() for _ in range(batch_size)]


def encode_conditioned_prompt(
    pipe: StableDiffusion3Pipeline,
    tokenizers,
    prompt_texts: List[str],
    max_sequence_length: int,
    device: torch.device,
    numeric_params: List[Dict],
    categorical_params: List[Dict],
    numeric_encoder: Optional[NumericEncoder],
    categorical_encoder: Optional[CategoricalEncoder],
    numeric_keys: List[str],
    categorical_keys: List[str],
    tokens_by_key: Dict[str, str],
):
    return encode_prompt(
        text_encoders=[pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
        tokenizers=list(tokenizers),
        prompt=prompt_texts,
        max_sequence_length=max_sequence_length,
        device=device,
        numerical_params=numeric_params,
        numeric_encoder=numeric_encoder,
        categorical_params=categorical_params,
        categorical_encoder=categorical_encoder,
        numeric_keys=numeric_keys,
        categorical_keys=categorical_keys,
        tokens_by_key=tokens_by_key,
    )


def generate_images_for_case(
    pipe: StableDiffusion3Pipeline,
    tokenizers,
    case_prompt: str,
    numeric_values: Dict,
    categorical_values: Dict,
    args: argparse.Namespace,
    device: torch.device,
    numeric_encoder: Optional[NumericEncoder],
    categorical_encoder: Optional[CategoricalEncoder],
    numeric_keys: List[str],
    categorical_keys: List[str],
    tokens_by_key: Dict[str, str],
    prompt_processor: PromptProcessor,
    generator: Optional[torch.Generator],
) -> Tuple[List, str]:
    conditioned_prompt = prompt_processor.process_parameter_tokens(
        case_prompt,
        {**numeric_values, **categorical_values},
    )

    prompt_texts = [conditioned_prompt] * args.num_images
    num_batch, cat_batch = build_param_batches(
        numeric_keys,
        categorical_keys,
        numeric_values,
        categorical_values,
        args.num_images,
    )

    prompt_embeds, pooled_prompt_embeds = encode_conditioned_prompt(
        pipe=pipe,
        tokenizers=tokenizers,
        prompt_texts=prompt_texts,
        max_sequence_length=args.max_sequence_length,
        device=device,
        numeric_params=num_batch,
        categorical_params=cat_batch,
        numeric_encoder=numeric_encoder,
        categorical_encoder=categorical_encoder,
        numeric_keys=numeric_keys,
        categorical_keys=categorical_keys,
        tokens_by_key=tokens_by_key,
    )

    call_kwargs = dict(
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
    )

    if generator is not None:
        call_kwargs["generator"] = generator

    if args.guidance_scale > 1.0:
        neg_prompts = [args.negative_prompt] * args.num_images
        negative_prompt_embeds, negative_pooled_prompt_embeds = encode_conditioned_prompt(
            pipe=pipe,
            tokenizers=tokenizers,
            prompt_texts=neg_prompts,
            max_sequence_length=args.max_sequence_length,
            device=device,
            numeric_params=None,
            categorical_params=None,
            numeric_encoder=None,
            categorical_encoder=None,
            numeric_keys=numeric_keys,
            categorical_keys=categorical_keys,
            tokens_by_key=tokens_by_key,
        )
        call_kwargs["negative_prompt_embeds"] = negative_prompt_embeds
        call_kwargs["negative_pooled_prompt_embeds"] = negative_pooled_prompt_embeds

    result = pipe(**call_kwargs)
    return result.images, conditioned_prompt


def save_case_outputs(
    images: List,
    output_dir: Path,
    case_name: str,
    metadata: Optional[Dict],
    save_metadata: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, image in enumerate(images):
        out_path = output_dir / f"{case_name}_{idx:03d}.png"
        image.save(out_path)
        logger.info("Saved image: %s", out_path)

    if save_metadata and metadata is not None:
        meta_path = output_dir / f"{case_name}_metadata.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=True)
        logger.info("Saved metadata: %s", meta_path)


def main() -> None:
    setup_logging()
    args = parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.cpu)
    dtype = pick_dtype(args.dtype, device)
    logger.info("Runtime: device=%s dtype=%s", device.type, dtype)

    numeric_keys, categories_vocab, tokens_by_key, schema_source = load_schema(
        checkpoint_dir=checkpoint_dir,
        schema_file=args.schema_file,
        fallback_schema=args.param_schema,
    )
    categorical_keys = list(categories_vocab.keys())
    logger.info(
        "Schema loaded (%s): numeric=%s categorical=%s",
        schema_source,
        numeric_keys,
        categorical_keys,
    )

    # Model + LoRA
    pipe = load_pipeline_with_lora(args, device, dtype, checkpoint_dir)

    # Tokenizers + embedding resize for added schema tokens
    tokenizer_one, tokenizer_two, tokenizer_three, num_added_one, num_added_two = setup_tokenizers(
        args.pretrained_model_name_or_path,
        revision=args.revision,
        tokens_by_key=tokens_by_key,
    )
    maybe_resize_embeddings(pipe, tokenizer_one, tokenizer_two, num_added_one, num_added_two)
    tokenizers = (tokenizer_one, tokenizer_two, tokenizer_three)

    # Parameter encoders
    out_dims = {
        "clip_l": int(getattr(pipe.text_encoder.config, "hidden_size", 768)),
        "clip_g": int(getattr(pipe.text_encoder_2.config, "hidden_size", 1280)),
    }
    numeric_encoder, categorical_encoder = load_parameter_encoders(
        checkpoint_dir=checkpoint_dir,
        numeric_keys=numeric_keys,
        categories_vocab=categories_vocab,
        out_dims=out_dims,
        device=device,
        dtype=dtype,
        cat_embed_dim=args.cat_embed_dim,
        allow_prompt_only=args.allow_prompt_only,
    )

    prompt_processor = PromptProcessor(tokens_by_key=tokens_by_key)
    extractor = ParameterExtractor()

    # Single prompt mode
    if args.prompt is not None:
        numeric_values = parse_json_object(args.numeric_params_json, "--numeric_params_json")
        categorical_values = parse_json_object(args.categorical_params_json, "--categorical_params_json")
        generator, effective_seed = build_generator(
            device=device,
            seed=args.seed,
            seed_mode="fixed",
            case_index_zero_based=0,
        )

        images, conditioned_prompt = generate_images_for_case(
            pipe=pipe,
            tokenizers=tokenizers,
            case_prompt=args.prompt,
            numeric_values=numeric_values,
            categorical_values=categorical_values,
            args=args,
            device=device,
            numeric_encoder=numeric_encoder,
            categorical_encoder=categorical_encoder,
            numeric_keys=numeric_keys,
            categorical_keys=categorical_keys,
            tokens_by_key=tokens_by_key,
            prompt_processor=prompt_processor,
            generator=generator,
        )

        metadata = {
            "mode": "single",
            "raw_prompt": args.prompt,
            "conditioned_prompt": conditioned_prompt,
            "numeric_values": numeric_values,
            "categorical_values": categorical_values,
            "schema_source": schema_source,
            "schema_numeric_keys": numeric_keys,
            "schema_categorical_keys": categorical_keys,
            "seed": effective_seed,
        }
        save_case_outputs(images, output_dir, "single", metadata, args.save_metadata)
        logger.info("Inference completed successfully (single mode).")
        return

    # Batch mode from condition files
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    condition_files = collect_condition_files(input_dir, args.recursive, args.max_cases)
    if not condition_files:
        raise RuntimeError(f"No .txt condition files found in {input_dir}")

    logger.info("Batch mode: %d condition files selected", len(condition_files))

    for idx, cond_path in enumerate(condition_files, start=1):
        raw_prompt = cond_path.read_text(encoding="utf-8", errors="ignore").strip()
        extracted = extractor.extract_params(
            raw_prompt,
            param_stats=None,
            numeric_keys=numeric_keys,
            categorical_keys=categorical_keys,
        )
        numeric_values = {k: extracted.get(k, None) for k in numeric_keys}
        categorical_values = {k: extracted.get(k, None) for k in categorical_keys}
        generator, effective_seed = build_generator(
            device=device,
            seed=args.seed,
            seed_mode=args.seed_mode,
            case_index_zero_based=idx - 1,
        )

        images, conditioned_prompt = generate_images_for_case(
            pipe=pipe,
            tokenizers=tokenizers,
            case_prompt=raw_prompt,
            numeric_values=numeric_values,
            categorical_values=categorical_values,
            args=args,
            device=device,
            numeric_encoder=numeric_encoder,
            categorical_encoder=categorical_encoder,
            numeric_keys=numeric_keys,
            categorical_keys=categorical_keys,
            tokens_by_key=tokens_by_key,
            prompt_processor=prompt_processor,
            generator=generator,
        )

        case_name = cond_path.stem
        case_output_dir = output_dir / case_name
        metadata = {
            "mode": "batch",
            "case_index": idx,
            "source_file": str(cond_path),
            "raw_prompt": raw_prompt,
            "conditioned_prompt": conditioned_prompt,
            "numeric_values": numeric_values,
            "categorical_values": categorical_values,
            "schema_source": schema_source,
            "schema_numeric_keys": numeric_keys,
            "schema_categorical_keys": categorical_keys,
            "seed": effective_seed,
        }
        save_case_outputs(images, case_output_dir, case_name, metadata, args.save_metadata)

    logger.info("Inference completed successfully (batch mode).")


if __name__ == "__main__":
    main()
