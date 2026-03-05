#!/usr/bin/env python3
"""
Text encoding and tokenization utilities for DreamBooth LoRA training
Handles multi-encoder support and parameter token injection
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from transformers import CLIPTokenizer, T5TokenizerFast
import re

logger = logging.getLogger(__name__)

# Parameter tokens are now dynamically loaded from schema configuration

def _ensure_list(x):
    # Accept str, List[str], Tuple[str, ...]
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]

def unwrap_model(model):
    """
    FIXED: Unwrap DistributedDataParallel (DDP) models to access original methods
    This is essential for multi-GPU training compatibility
    """
    if hasattr(model, 'module'):
        return model.module
    else:
        return model


def get_model_device(model):
    """Get the device of a model, handling DDP wrapping"""
    unwrapped = unwrap_model(model)
    return next(unwrapped.parameters()).device


def get_model_dtype(model):
    """Get the dtype of a model, handling DDP wrapping"""
    unwrapped = unwrap_model(model)
    return unwrapped.dtype


def setup_tokenizers(pretrained_model_name_or_path, revision=None, tokens_by_key=None):
    """Setup and configure tokenizers with dynamic parameter tokens from schema"""
    # Gather all special tokens from schema
    special_tokens = []
    if tokens_by_key:
        for token_list in tokens_by_key.values():
            if isinstance(token_list, list):
                special_tokens.extend(token_list)
            else:
                special_tokens.append(token_list)
    # Remove duplicates while preserving order
    special_tokens = list(dict.fromkeys(special_tokens))
    
    # Load tokenizers
    tokenizer_one = CLIPTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=revision,
    )
    tokenizer_two = CLIPTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="tokenizer_2", 
        revision=revision,
    )
    tokenizer_three = T5TokenizerFast.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="tokenizer_3",
        revision=revision,
    )
    
    # Add parameter tokens to CLIP tokenizers
    num_added_one = 0
    num_added_two = 0
    if special_tokens:
        special_tokens_dict = {'additional_special_tokens': special_tokens}
        num_added_one = tokenizer_one.add_special_tokens(special_tokens_dict)
        num_added_two = tokenizer_two.add_special_tokens(special_tokens_dict)
        
        logger.info(f"Added {num_added_one} special tokens to tokenizer_one: {special_tokens}")
        logger.info(f"Added {num_added_two} special tokens to tokenizer_two: {special_tokens}")
        
        # Verify token IDs
        for token in special_tokens:
            token_id_one = tokenizer_one.convert_tokens_to_ids(token)
            token_id_two = tokenizer_two.convert_tokens_to_ids(token)
            logger.debug(f"Token '{token}': ID1={token_id_one}, ID2={token_id_two}")
    
    return tokenizer_one, tokenizer_two, tokenizer_three, num_added_one, num_added_two


def load_text_encoders(class_one, class_two, class_three, pretrained_model_path, revision=None, variant=None):
    """Load text encoders from pretrained model"""
    text_encoder_one = class_one.from_pretrained(
        pretrained_model_path, subfolder="text_encoder", revision=revision, variant=variant
    )
    text_encoder_two = class_two.from_pretrained(
        pretrained_model_path, subfolder="text_encoder_2", revision=revision, variant=variant
    )
    text_encoder_three = class_three.from_pretrained(
        pretrained_model_path, subfolder="text_encoder_3", revision=revision, variant=variant
    )
    return text_encoder_one, text_encoder_two, text_encoder_three


def tokenize_prompt(tokenizer, prompt, max_length=77):
    """Tokenize a single prompt with proper padding and truncation"""
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_inputs.input_ids


def validate_parameter_tokens(tokenizer, tokenized_ids, expected_tokens, params=None):
    """Validate that parameter tokens are present in tokenized sequence"""
    found_tokens = {}
    tokens_str = []
    
    for token in expected_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        found = (tokenized_ids == token_id).any().item()
        found_tokens[token] = found
        tokens_str.append(f"{token}={'✓' if found else '✗'}")
    
    if params:
        param_str = ", ".join([f"{k}={v}" for k, v in params.items() if v is not None])
    else:
        param_str = "No params"
    
    logger.debug(f"Token validation: {' '.join(tokens_str)} | Params: {param_str}")
    return all(found_tokens.values())


def encode_prompt_with_clip(
    text_encoder,
    tokenizer,
    prompt: Union[str, List[str]],
    device=None,
    text_input_ids=None,
    num_images_per_prompt: int = 1,
):
    """Encode prompt using CLIP text encoder"""
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids must be provided when the tokenizer is not specified")

    prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=True)
    pooled_prompt_embeds = prompt_embeds[0]
    prompt_embeds = prompt_embeds.hidden_states[-2]
    
    # Handle DDP wrapped models
    if hasattr(text_encoder, 'module'):
        dtype = text_encoder.module.dtype
    else:
        dtype = text_encoder.dtype

    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

    _, seq_len, _ = prompt_embeds.shape
    # duplicate text embeddings for each generation per prompt
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds, pooled_prompt_embeds


def encode_prompt_with_t5(
    text_encoder,
    tokenizer,
    max_sequence_length,
    prompt: Union[str, List[str]] = None,
    num_images_per_prompt: int = 1,
    device=None,
    text_input_ids=None,
):
    """Encode prompt using T5 text encoder"""
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids must be provided when the tokenizer is not specified")

    prompt_embeds = text_encoder(text_input_ids.to(device))[0]

    # Handle DDP wrapped models
    if hasattr(text_encoder, 'module'):
        dtype = text_encoder.module.dtype
    else:
        dtype = text_encoder.dtype

    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

    _, seq_len, _ = prompt_embeds.shape

    # duplicate text embeddings for each generation per prompt
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds


def inject_parameter_embeddings_corrected(
    prompt_embeds, 
    pooled_embeds, 
    text_input_ids,
    tokenizer,
    numerical_params, 
    categorical_params,
    numeric_encoder, 
    categorical_encoder,
    encoder_type: str,
    device=None
):
    """
    Inject parameter embeddings into text embeddings at token positions
    """
    batch_size = prompt_embeds.shape[0]
    
    # Process numerical parameters
    if numerical_params and numeric_encoder:
        # Convert to tensor format expected by numeric encoder
        # param_tensor = torch.zeros(batch_size, 3, device=device)  # [temp, time, mag]
        # Build params directly on the encoder’s device/dtype to avoid Float/Half mismatch
        enc_dev = next(numeric_encoder.parameters()).device
        enc_dtype = next(numeric_encoder.parameters()).dtype
        param_tensor = torch.zeros(batch_size, 3, device=enc_dev, dtype=enc_dtype)  # [temp, time, mag]
        
        for i, params in enumerate(numerical_params):
            if params.get('temperature') is not None:
                param_tensor[i, 0] = float(params['temperature'])
            if params.get('time') is not None:
                param_tensor[i, 1] = float(params['time'])
            if params.get('magnification') is not None:
                param_tensor[i, 2] = float(params['magnification'])
        
        # Get parameter embeddings from numeric encoder
        # numeric_out = numeric_encoder(param_tensor, encoder_type=encoder_type)
        # Match device & dtype to the encoder to avoid Float/Half mismatches
        enc_param = next(numeric_encoder.parameters())
        param_tensor = param_tensor.to(device=enc_param.device, dtype=enc_param.dtype)
        numeric_out = numeric_encoder(param_tensor, encoder_type=encoder_type)

        # normalize to token-level [B, 3, D]
        if isinstance(numeric_out, tuple):
            token_level = numeric_out[0]          # could be [B, 3, D] or [B, D]
        else:
            token_level = numeric_out             # tensor

        if token_level.dim() == 2:
            # single vector per sample -> use it for all 3 numeric tokens
            token_level = token_level.unsqueeze(1).repeat(1, 3, 1)
        elif token_level.dim() == 3 and token_level.size(1) != 3:
            # if an encoder returns a different # of param tokens, coerce to 3
            token_level = token_level[:, :3, :]
            if token_level.size(1) < 3:
                pad = torch.zeros(
                    token_level.size(0), 3 - token_level.size(1), token_level.size(2),
                    device=token_level.device, dtype=token_level.dtype
                )
                token_level = torch.cat([token_level, pad], dim=1)

        param_embeds = token_level  # [B, 3, D]

        # Replace parameter tokens with embeddings
        token_map = {
            '<proc_temp>': 0,
            '<proc_time>': 1,
            '<proc_mag>': 2
        }
        
        for token, param_idx in token_map.items():
            token_id = tokenizer.convert_tokens_to_ids(token)
            # Find positions of this token in the batch
            for batch_idx in range(batch_size):
                token_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
                for pos in token_positions:
                    prompt_embeds[batch_idx, pos] = param_embeds[batch_idx, param_idx]
    
    # Process categorical parameters - FIXED: Handle tensor output properly
    if categorical_params and categorical_encoder:
        # Get categorical embeddings - this returns a tensor [B, D], not a dict
        cat_embeds = categorical_encoder(categorical_params, encoder_type=encoder_type)
        
        # Check if we have any categorical parameters to process
        has_cooling = any(params.get('cooling_type') is not None for params in categorical_params)
        has_micro = any(params.get('micro_type') is not None for params in categorical_params)
        
        if has_cooling or has_micro:
            # For categorical encoder that returns single embedding per sample,
            # we need to use the same embedding for both categorical tokens
            # Replace categorical tokens
            cat_tokens = ['<cooling_type>', '<micro_type>']
            
            for token in cat_tokens:
                token_id = tokenizer.convert_tokens_to_ids(token)
                # Find positions of this token in the batch
                for batch_idx in range(batch_size):
                    token_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
                    if len(token_positions) > 0:
                        for pos in token_positions:
                            # Use the categorical embedding for this batch item
                            prompt_embeds[batch_idx, pos] = cat_embeds[batch_idx]
    
    return prompt_embeds, pooled_embeds


def inject_parameter_embeddings_schema_aware(
    prompt_embeds, 
    pooled_embeds, 
    text_input_ids,
    tokenizer,
    numerical_params, 
    categorical_params,
    numeric_encoder, 
    categorical_encoder,
    encoder_type: str,
    numeric_keys=None,
    categorical_keys=None,
    tokens_by_key=None,
    device=None
):
    """
    FIXED: Schema-aware parameter embedding injection for flexible datasets
    
    This function now dynamically handles different parameter counts:
    - UHCS: 3 numeric params (temperature, time, magnification)
    - Aachen: 2 numeric params (phase_temp, dist_edge)
    """
    batch_size = prompt_embeds.shape[0]
    numeric_keys = numeric_keys or ['temperature', 'time', 'magnification']
    categorical_keys = categorical_keys or ['cooling_type', 'micro_type']
    tokens_by_key = tokens_by_key or {}
    
    # Process numerical parameters with DYNAMIC parameter count
    if numerical_params and numeric_encoder:
        enc_dev = next(numeric_encoder.parameters()).device
        enc_dtype = next(numeric_encoder.parameters()).dtype
        
        # FIXED: Use actual numeric encoder parameter count instead of hard-coded 3
        n_numeric = getattr(numeric_encoder, 'n_params', len(numeric_keys))
        
        # CRITICAL FIX: Dynamic tensor size based on actual encoder configuration
        param_tensor = torch.zeros(batch_size, n_numeric, device=enc_dev, dtype=enc_dtype)
        
        # Map parameter values to tensor positions using encoder's param_order
        encoder_param_order = getattr(numeric_encoder, 'param_order', numeric_keys[:n_numeric])
        
        for i, params in enumerate(numerical_params):
            for j, key in enumerate(encoder_param_order):
                if j < n_numeric:  # Safety check
                    value = params.get(key)
                    if value is not None:
                        param_tensor[i, j] = float(value)
        
        # Get parameter embeddings from numeric encoder
        numeric_out = numeric_encoder(param_tensor, encoder_type=encoder_type)
        
        # Normalize to token-level [B, N, D]
        if isinstance(numeric_out, tuple):
            token_level = numeric_out[0]
        else:
            token_level = numeric_out
            
        if token_level.dim() == 2:
            # Single vector per sample -> broadcast to all numeric tokens
            token_level = token_level.unsqueeze(1).repeat(1, n_numeric, 1)
        elif token_level.dim() == 3:
            # Ensure we have the right number of parameter dimensions
            if token_level.size(1) != n_numeric:
                if token_level.size(1) < n_numeric:
                    # Pad with zeros if we have fewer outputs than expected
                    pad = torch.zeros(
                        token_level.size(0), n_numeric - token_level.size(1), token_level.size(2),
                        device=token_level.device, dtype=token_level.dtype
                    )
                    token_level = torch.cat([token_level, pad], dim=1)
                else:
                    # Truncate if we have more outputs than expected
                    token_level = token_level[:, :n_numeric, :]

        param_embeds = token_level  # [B, N, D]

        # Replace parameter tokens with embeddings using encoder's parameter order
        for j, key in enumerate(encoder_param_order):
            if j < n_numeric:  # Safety check
                token = tokens_by_key.get(key)
                if token:
                    token_id = tokenizer.convert_tokens_to_ids(token)
                    if token_id != tokenizer.unk_token_id:  # Valid token
                        for batch_idx in range(batch_size):
                            token_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
                            for pos in token_positions:
                                prompt_embeds[batch_idx, pos] = param_embeds[batch_idx, j]
    
    # Process categorical parameters with dynamic keys
    if categorical_params and categorical_encoder:
        cat_embeds = categorical_encoder(categorical_params, encoder_type=encoder_type)
        
        # Check if we have categorical parameters to process
        has_categorical = any(
            any(params.get(key) is not None for key in categorical_keys) 
            for params in categorical_params
        )
        
        if has_categorical:
            # Handle different categorical encoder output formats
            if cat_embeds.dim() == 2:
                # Single embedding per sample [B, D] - use for all categorical tokens
                for key in categorical_keys:
                    token = tokens_by_key.get(key)
                    if token:
                        token_id = tokenizer.convert_tokens_to_ids(token)
                        if token_id != tokenizer.unk_token_id:
                            for batch_idx in range(batch_size):
                                token_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
                                for pos in token_positions:
                                    prompt_embeds[batch_idx, pos] = cat_embeds[batch_idx]
            
            elif cat_embeds.dim() == 3:
                # Per-category embeddings [B, K, D] - use specific embedding per token
                for j, key in enumerate(categorical_keys):
                    if j < cat_embeds.size(1):  # Ensure we don't exceed available embeddings
                        token = tokens_by_key.get(key)
                        if token:
                            token_id = tokenizer.convert_tokens_to_ids(token)
                            if token_id != tokenizer.unk_token_id:
                                for batch_idx in range(batch_size):
                                    token_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
                                    for pos in token_positions:
                                        prompt_embeds[batch_idx, pos] = cat_embeds[batch_idx, j]
    
    return prompt_embeds, pooled_embeds


def find_token_positions(tokenizer, text_input_ids, token):
    """Find positions of a specific token in the input IDs"""
    token_id = tokenizer.convert_tokens_to_ids(token)
    positions = []
    
    for batch_idx in range(text_input_ids.shape[0]):
        batch_positions = (text_input_ids[batch_idx] == token_id).nonzero(as_tuple=True)[0]
        positions.append(batch_positions)
    
    return positions


def replace_token_embeddings_at_positions(
    prompt_embeds,
    text_input_ids,
    tokenizer,
    parameter_embeddings,
    token_to_param_map,
    device=None
):
    """Replace token embeddings at specific positions with parameter embeddings"""
    for token, param_key in token_to_param_map.items():
        if param_key in parameter_embeddings:
            token_positions = find_token_positions(tokenizer, text_input_ids, token)
            
            for batch_idx, positions in enumerate(token_positions):
                for pos in positions:
                    prompt_embeds[batch_idx, pos] = parameter_embeddings[param_key][batch_idx]
    
    return prompt_embeds


def encode_prompt(
    text_encoders,
    tokenizers,
    prompt: Union[str, List[str]],
    max_sequence_length,
    device=None,
    num_images_per_prompt: int = 1,
    text_input_ids_list=None,
    numerical_params=None,
    numeric_encoder=None,
    categorical_params=None,
    categorical_encoder=None,
    # I added NEW here: Schema-aware parameters
    numeric_keys=None,
    categorical_keys=None,
    tokens_by_key=None,
):
    """
    NEW: Schema-aware encode_prompt with dynamic parameter conditioning
    
    Args:
        text_encoders: List of text encoders
        tokenizers: List of tokenizers
        prompt: Text prompt(s) to encode
        max_sequence_length: Maximum sequence length for T5
        device: Device for computations
        num_images_per_prompt: Number of images per prompt
        text_input_ids_list: Pre-tokenized input IDs
        numerical_params: Numerical parameter data
        numeric_encoder: Numeric parameter encoder
        categorical_params: Categorical parameter data
        categorical_encoder: Categorical parameter encoder
        numeric_keys: List of numeric parameter keys (schema-driven)
        categorical_keys: List of categorical parameter keys (schema-driven)
        tokens_by_key: Mapping from parameter keys to tokens (schema-driven)
    """
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    # Process CLIP encoders
    clip_tokenizers = tokenizers[:2]
    clip_text_encoders = text_encoders[:2]
    clip_prompt_embeds_list = []
    clip_pooled_prompt_embeds_list = []

    for i, (tokenizer, text_encoder) in enumerate(zip(clip_tokenizers, clip_text_encoders)):
        encoder_type = 'clip_l' if i == 0 else 'clip_g'
        
        # Tokenize prompts
        if text_input_ids_list and text_input_ids_list[i] is not None:
            text_input_ids = text_input_ids_list[i].to(device)
        else:
            text_inputs = tokenizer(
                prompt,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids.to(device)
        
        # Get text embeddings
        prompt_embeds, pooled_prompt_embeds = encode_prompt_with_clip(
            text_encoder, tokenizer, prompt, device, text_input_ids, num_images_per_prompt
        )
        
        # Use schema-aware parameter injection if schema info is provided
        if tokens_by_key and (numeric_keys or categorical_keys):
            prompt_embeds, pooled_prompt_embeds = inject_parameter_embeddings_schema_aware(
                prompt_embeds, pooled_prompt_embeds, text_input_ids, tokenizer,
                numerical_params, categorical_params, numeric_encoder, categorical_encoder,
                encoder_type, numeric_keys, categorical_keys, tokens_by_key, device
            )
        # Fallback to legacy injection for backward compatibility
        elif (numerical_params or categorical_params) and (numeric_encoder or categorical_encoder):
            prompt_embeds, pooled_prompt_embeds = inject_parameter_embeddings_corrected(
                prompt_embeds, pooled_prompt_embeds, text_input_ids, tokenizer,
                numerical_params, categorical_params, numeric_encoder, categorical_encoder,
                encoder_type, device
            )
        
        # Pad embeddings to standard size (4096D)
        if prompt_embeds.shape[-1] < 4096:
            padding = torch.zeros(
                (*prompt_embeds.shape[:-1], 4096 - prompt_embeds.shape[-1]),
                dtype=prompt_embeds.dtype, device=device
            )
            prompt_embeds = torch.cat([prompt_embeds, padding], dim=-1)
        
        clip_prompt_embeds_list.append(prompt_embeds)
        clip_pooled_prompt_embeds_list.append(pooled_prompt_embeds)
    
    # Process T5 encoder
    t5_prompt_embeds = None
    if len(text_encoders) > 2 and text_encoders[2] is not None:
        t5_text_encoder = text_encoders[2]
        t5_tokenizer = tokenizers[2] if len(tokenizers) > 2 else None
        text_input_ids = text_input_ids_list[2] if text_input_ids_list and len(text_input_ids_list) > 2 else None
        
        t5_prompt_embeds = encode_prompt_with_t5(
            t5_text_encoder, t5_tokenizer, max_sequence_length,
            prompt, num_images_per_prompt, device, text_input_ids
        )
    
    # Combine embeddings
    clip_embeds = torch.cat(clip_prompt_embeds_list, dim=1)
    pooled_prompt_embeds = torch.cat(clip_pooled_prompt_embeds_list, dim=-1)
    
    if t5_prompt_embeds is not None:
        prompt_embeds = torch.cat([clip_embeds, t5_prompt_embeds], dim=1)
    else:
        prompt_embeds = clip_embeds
    
    return prompt_embeds, pooled_prompt_embeds


def process_parameter_tokens_in_prompt(prompt, params, tokenizer=None):
    """Process parameter tokens in prompt - placeholder implementation"""
    # This would implement sophisticated prompt processing
    # For now, return the prompt as-is
    return prompt


def compute_text_embeddings(
    prompt_batch, 
    text_encoders, 
    tokenizers, 
    max_sequence_length,
    numerical_params=None,
    categorical_params=None,
    numeric_encoder=None,
    categorical_encoder=None,
    device=None
):
    """Compute text embeddings for a batch of prompts"""
    return encode_prompt(
        text_encoders=text_encoders,
        tokenizers=tokenizers,
        prompt=prompt_batch,
        max_sequence_length=max_sequence_length,
        device=device,
        numerical_params=numerical_params,
        categorical_params=categorical_params,
        numeric_encoder=numeric_encoder,
        categorical_encoder=categorical_encoder,
    )


def resize_text_encoder_embeddings(text_encoders, num_added_tokens_list):
    """Resize text encoder embeddings to accommodate new tokens"""
    for i, (text_encoder, num_added_tokens) in enumerate(zip(text_encoders, num_added_tokens_list)):
        if num_added_tokens > 0:
            text_encoder.resize_token_embeddings(text_encoder.config.vocab_size + num_added_tokens)
            logger.info(f"Resized text_encoder_{i+1} embeddings by {num_added_tokens} tokens")


def get_text_encoder_info(text_encoders):
    """Get information about text encoders"""
    info = {}
    for i, encoder in enumerate(text_encoders):
        info[f"encoder_{i+1}"] = {
            "vocab_size": encoder.config.vocab_size,
            "hidden_size": encoder.config.hidden_size,
            "num_parameters": sum(p.numel() for p in encoder.parameters()),
        }
    return info


def example_corrected_parameter_conditioning():
    """Example of how to use the corrected parameter conditioning"""
    # This is a documentation/example function
    logger.info("Example parameter conditioning workflow:")
    logger.info("1. Setup tokenizers with parameter tokens")
    logger.info("2. Initialize numeric and categorical encoders")
    logger.info("3. Process prompts with parameter injection")
    logger.info("4. Encode with text encoders")


def validate_corrected_approach(tokenizer, prompt, params):
    """Validate the corrected parameter conditioning approach"""
    # Tokenize the prompt
    tokenized = tokenizer(prompt, return_tensors="pt")
    
    # Check for parameter tokens
    expected_tokens = []
    if params.get('temperature') is not None:
        expected_tokens.append('<proc_temp>')
    if params.get('time') is not None:
        expected_tokens.append('<proc_time>')
    if params.get('magnification') is not None:
        expected_tokens.append('<proc_mag>')
    if params.get('cooling_type') is not None:
        expected_tokens.append('<cooling_type>')
    if params.get('micro_type') is not None:
        expected_tokens.append('<micro_type>')
    
    return validate_parameter_tokens(tokenizer, tokenized.input_ids, expected_tokens, params)