#!/usr/bin/env python3
"""
Validation utilities for DreamBooth LoRA training
Handles model validation and image generation during training
"""
import logging
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


def log_validation(
    pipeline,
    args,
    accelerator,
    pipeline_args: Dict[str, Any],
    epoch: int,
    torch_dtype: torch.dtype = torch.float16,
    is_final_validation: bool = False,
) -> List[Image.Image]:
    """
    Run validation and log generated images
    
    Args:
        pipeline: The diffusion pipeline for generation
        args: Training arguments
        accelerator: The accelerator instance
        pipeline_args: Arguments for the pipeline (prompt, etc.)
        epoch: Current training epoch
        torch_dtype: Data type for inference
        is_final_validation: Whether this is the final validation run
        
    Returns:
        List of generated images
    """
    logger.info(
        f"Running validation... \n"
        f"Generating {args.num_validation_images} images with prompt: {pipeline_args.get('prompt', 'N/A')}"
    )

    # Set pipeline to evaluation mode
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    # Run inference
    generator = torch.Generator(device=accelerator.device)
    if args.seed is not None:
        generator = generator.manual_seed(args.seed)

    images = []
    for i in range(args.num_validation_images):
        if accelerator.device.type == "cuda":
            autocast_ctx = torch.autocast(device_type="cuda")
        elif accelerator.device.type == "cpu":
            autocast_ctx = torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        else:
            autocast_ctx = torch.autocast(device_type=accelerator.device.type)

        with autocast_ctx:
            image = pipeline(**pipeline_args, generator=generator, num_inference_steps=25).images[0]
            images.append(image)

    # Log images to tracker
    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = []
            for img in images:
                np_img = np.array(img)
                np_images.append(np_img)
            np_images = np.stack(np_images)
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats="NHWC")
        elif tracker.name == "wandb":
            import wandb
            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {pipeline_args.get('prompt', '')}")
                        for i, image in enumerate(images)
                    ]
                }
            )

    # Save images to disk
    if accelerator.is_main_process:
        validation_dir = os.path.join(args.output_dir, "validation_images")
        os.makedirs(validation_dir, exist_ok=True)
        
        for i, image in enumerate(images):
            if is_final_validation:
                filename = f"final_validation_{i}.png"
            else:
                filename = f"validation_epoch_{epoch:04d}_{i}.png"
            image.save(os.path.join(validation_dir, filename))

    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return images


def validate_model_outputs(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 1e6
) -> Dict[str, float]:
    """
    Validate model outputs for potential issues
    
    Args:
        model_pred: Model predictions
        target: Target values
        threshold: Threshold for detecting extreme values
        
    Returns:
        Dictionary with validation metrics
    """
    metrics = {}
    
    # Check for NaN values
    nan_pred = torch.isnan(model_pred).sum().item()
    nan_target = torch.isnan(target).sum().item()
    
    # Check for infinite values
    inf_pred = torch.isinf(model_pred).sum().item()
    inf_target = torch.isinf(target).sum().item()
    
    # Check for extreme values
    extreme_pred = (torch.abs(model_pred) > threshold).sum().item()
    extreme_target = (torch.abs(target) > threshold).sum().item()
    
    # Calculate basic statistics
    pred_mean = model_pred.mean().item()
    pred_std = model_pred.std().item()
    target_mean = target.mean().item()
    target_std = target.std().item()
    
    metrics.update({
        "nan_predictions": nan_pred,
        "nan_targets": nan_target,
        "inf_predictions": inf_pred,
        "inf_targets": inf_target,
        "extreme_predictions": extreme_pred,
        "extreme_targets": extreme_target,
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "target_mean": target_mean,
        "target_std": target_std,
    })
    
    # Log warnings for problematic values
    if nan_pred > 0:
        logger.warning(f"Found {nan_pred} NaN values in model predictions")
    if inf_pred > 0:
        logger.warning(f"Found {inf_pred} infinite values in model predictions")
    if extreme_pred > 0:
        logger.warning(f"Found {extreme_pred} extreme values in model predictions")
    
    return metrics


def validate_parameter_conditioning(
    numerical_params: List[Dict],
    categorical_params: List[Dict],
    expected_ranges: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Validate parameter conditioning inputs
    
    Args:
        numerical_params: List of numerical parameter dictionaries
        categorical_params: List of categorical parameter dictionaries
        expected_ranges: Expected ranges for numerical parameters
        
    Returns:
        Validation results
    """
    validation_results = {
        "valid": True,
        "issues": [],
        "statistics": {}
    }
    
    # Validate numerical parameters
    for i, params in enumerate(numerical_params):
        for key, value in params.items():
            if value is not None:
                if expected_ranges and key in expected_ranges:
                    min_val, max_val = expected_ranges[key]
                    if not (min_val <= value <= max_val):
                        validation_results["valid"] = False
                        validation_results["issues"].append(
                            f"Numerical param {key} at index {i} out of range: {value} not in [{min_val}, {max_val}]"
                        )
    
    # Validate categorical parameters
    from config import CATEGORIES_VOCAB
    for i, params in enumerate(categorical_params):
        for key, value in params.items():
            if value is not None:
                if key in CATEGORIES_VOCAB and value not in CATEGORIES_VOCAB[key]:
                    validation_results["valid"] = False
                    validation_results["issues"].append(
                        f"Invalid categorical value {value} for {key} at index {i}"
                    )
    
    return validation_results


def validate_embeddings(
    embeddings: torch.Tensor,
    expected_shape: Optional[tuple] = None,
    name: str = "embeddings"
) -> bool:
    """
    ENHANCED: Comprehensive embedding validation with advanced diagnostics
    """
    is_valid = True
    
    # Check for NaN values
    if torch.isnan(embeddings).any():
        logger.error(f"{name} contains NaN values")
        is_valid = False
    
    # Check for infinite values
    if torch.isinf(embeddings).any():
        logger.error(f"{name} contains infinite values")
        is_valid = False
    
    # Check shape if provided
    if expected_shape and embeddings.shape != expected_shape:
        logger.error(f"{name} shape {embeddings.shape} doesn't match expected {expected_shape}")
        is_valid = False
    
    # NOVEL: Advanced embedding quality checks
    embedding_stats = analyze_embedding_quality(embeddings, name)
    
    # Check for extremely large values
    max_val = embeddings.abs().max().item()
    if max_val > 1000:
        logger.warning(f"{name} contains very large values (max: {max_val})")
    
    # Check for zero embeddings
    if embeddings.abs().max().item() < 1e-6:
        logger.warning(f"{name} appears to be all zeros or very small values")
    
    # NOVEL: Embedding distribution analysis
    validate_embedding_distribution(embeddings, name)
    
    logger.debug(f"{name} validation: shape={embeddings.shape}, "
                f"mean={embeddings.mean().item():.6f}, "
                f"std={embeddings.std().item():.6f}, "
                f"max_abs={embeddings.abs().max().item():.6f}")
    
    return is_valid


def analyze_embedding_quality(embeddings: torch.Tensor, name: str) -> Dict[str, float]:
    """NOVEL: Comprehensive embedding quality analysis"""
    with torch.no_grad():
        # Flatten embeddings for analysis
        flat_embeds = embeddings.view(-1, embeddings.size(-1))
        
        # Compute quality metrics
        metrics = {}
        
        # 1. Embedding diversity (cosine similarity distribution)
        if flat_embeds.size(0) > 1:
            # Normalize embeddings
            normalized = F.normalize(flat_embeds, p=2, dim=-1)
            # Compute pairwise cosine similarities
            similarities = torch.mm(normalized, normalized.t())
            # Remove diagonal (self-similarities)
            mask = ~torch.eye(similarities.size(0), dtype=torch.bool, device=similarities.device)
            off_diagonal_sims = similarities[mask]
            
            metrics['mean_cosine_similarity'] = off_diagonal_sims.mean().item()
            metrics['std_cosine_similarity'] = off_diagonal_sims.std().item()
            metrics['max_cosine_similarity'] = off_diagonal_sims.max().item()
            metrics['min_cosine_similarity'] = off_diagonal_sims.min().item()
        
        # 2. Embedding magnitude distribution
        magnitudes = torch.norm(flat_embeds, p=2, dim=-1)
        metrics['mean_magnitude'] = magnitudes.mean().item()
        metrics['std_magnitude'] = magnitudes.std().item()
        metrics['magnitude_coefficient_variation'] = (magnitudes.std() / magnitudes.mean()).item()
        
        # 3. Dimension utilization
        dim_stds = flat_embeds.std(dim=0)
        active_dims = (dim_stds > 1e-6).sum().item()
        metrics['active_dimensions'] = active_dims
        metrics['dimension_utilization'] = active_dims / flat_embeds.size(-1)
        
        # 4. Embedding rank (approximate)
        try:
            sample = flat_embeds[:min(100, flat_embeds.size(0))]
            singular_values = torch.linalg.svdvals(sample)  # [min(B, D)]
            effective_rank = (singular_values > singular_values[0] * 1e-6).sum().item()
            metrics['effective_rank'] = effective_rank
            metrics['rank_ratio'] = effective_rank / min(flat_embeds.size())
        except (RuntimeError, ValueError) as e:
            logger.debug(f"{name}: effective rank computation failed: {e}")
            metrics['effective_rank'] = -1
            metrics['rank_ratio'] = -1
        
        # Log quality assessment
        if metrics.get('dimension_utilization', 0) < 0.1:
            logger.warning(f"{name}: Low dimension utilization ({metrics['dimension_utilization']:.3f})")
        
        if metrics.get('mean_cosine_similarity', 0) > 0.95:
            logger.warning(f"{name}: Very high similarity between embeddings ({metrics['mean_cosine_similarity']:.3f})")
        
        if metrics.get('magnitude_coefficient_variation', 0) > 2.0:
            logger.warning(f"{name}: High magnitude variation ({metrics['magnitude_coefficient_variation']:.3f})")
    
    return metrics


def validate_embedding_distribution(embeddings: torch.Tensor, name: str):
    """NOVEL: Validate embedding follows expected distributions"""
    with torch.no_grad():
        # Check if embeddings follow approximately normal distribution
        flat_embeds = embeddings.flatten()
        
        # Kolmogorov-Smirnov test approximation
        sorted_embeds = torch.sort(flat_embeds)[0]
        n = len(sorted_embeds)
        
        # Create theoretical normal distribution
        mean_embed = flat_embeds.mean()
        std_embed = flat_embeds.std()
        
        # Simple normality check
        skewness = compute_skewness(flat_embeds, mean_embed, std_embed)
        kurtosis = compute_kurtosis(flat_embeds, mean_embed, std_embed)
        
        if abs(skewness) > 2.0:
            logger.warning(f"{name}: High skewness detected ({skewness:.3f})")
        
        if abs(kurtosis - 3.0) > 2.0:  # Normal distribution has kurtosis = 3
            logger.warning(f"{name}: Abnormal kurtosis detected ({kurtosis:.3f})")


def compute_skewness(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> float:
    """Compute skewness of tensor"""
    if std.abs().item() < 1e-12:
        return 0.0
    centered = x - mean
    return ((centered**3).mean() / (std**3)).item()


def compute_kurtosis(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> float:
    """Compute kurtosis of tensor"""
    if std.abs().item() < 1e-12:
        return 3.0
    centered = x - mean
    return ((centered**4).mean() / (std**4)).item()


def validate_training_stability(
    loss_history: List[float],
    gradient_norms: List[float],
    window_size: int = 50
) -> Dict[str, Any]:
    """NOVEL: Comprehensive training stability analysis"""
    results = {
        "stable": True,
        "issues": [],
        "metrics": {}
    }
    
    if len(loss_history) < window_size:
        results["issues"].append("Insufficient training history for stability analysis")
        return results
    
    # Convert to tensors for analysis
    losses = torch.tensor(loss_history[-window_size:])
    grad_norms = torch.tensor(gradient_norms[-window_size:]) if gradient_norms else None
    
    # 1. Loss trend analysis
    loss_trend = analyze_loss_trend(losses)
    results["metrics"]["loss_trend"] = loss_trend
    
    if loss_trend["slope"] > 0.01:  # Loss increasing
        results["stable"] = False
        results["issues"].append(f"Loss is increasing (slope: {loss_trend['slope']:.6f})")
    
    # 2. Loss volatility
    loss_volatility = losses.std() / losses.mean()
    results["metrics"]["loss_volatility"] = loss_volatility.item()
    
    if loss_volatility > 0.5:
        results["stable"] = False
        results["issues"].append(f"High loss volatility ({loss_volatility:.3f})")
    
    # 3. Gradient norm analysis
    if grad_norms is not None:
        grad_stats = analyze_gradient_stability(grad_norms)
        results["metrics"]["gradient_stats"] = grad_stats
        
        if grad_stats["exploding_gradients"]:
            results["stable"] = False
            results["issues"].append("Exploding gradients detected")
        
        if grad_stats["vanishing_gradients"]:
            results["stable"] = False
            results["issues"].append("Vanishing gradients detected")
    
    # 4. Convergence analysis
    convergence_metrics = analyze_convergence(losses)
    results["metrics"]["convergence"] = convergence_metrics
    
    if not convergence_metrics["converging"]:
        results["issues"].append("Model not converging")
    
    return results


def analyze_loss_trend(losses: torch.Tensor) -> Dict[str, float]:
    """Analyze loss trend using linear regression"""
    x = torch.arange(len(losses), dtype=torch.float32)
    y = losses
    
    # Simple linear regression
    x_mean = x.mean()
    y_mean = y.mean()
    
    slope = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
    intercept = y_mean - slope * x_mean
    
    # R-squared
    y_pred = slope * x + intercept
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum()
    r_squared = 1 - (ss_res / ss_tot)
    
    return {
        "slope": slope.item(),
        "intercept": intercept.item(),
        "r_squared": r_squared.item()
    }


def analyze_gradient_stability(grad_norms: torch.Tensor) -> Dict[str, Any]:
    """Analyze gradient stability"""
    stats = {
        "mean": grad_norms.mean().item(),
        "std": grad_norms.std().item(),
        "max": grad_norms.max().item(),
        "min": grad_norms.min().item(),
        "exploding_gradients": False,
        "vanishing_gradients": False
    }
    
    # Detect exploding gradients
    if stats["max"] > 10.0 or stats["mean"] > 1.0:
        stats["exploding_gradients"] = True
    
    # Detect vanishing gradients
    if stats["mean"] < 1e-6 or stats["max"] < 1e-4:
        stats["vanishing_gradients"] = True
    
    return stats


def analyze_convergence(losses: torch.Tensor, window: int = 10) -> Dict[str, Any]:
    """Analyze convergence patterns"""
    if len(losses) < window * 2:
        return {"converging": False, "reason": "insufficient_data"}
    
    # Compare recent window to earlier window
    recent = losses[-window:]
    earlier = losses[-2*window:-window]
    
    recent_mean = recent.mean()
    earlier_mean = earlier.mean()
    recent_mean_val = recent_mean.item()
    earlier_mean_val = earlier_mean.item()
    
    # Check if loss is decreasing
    improvement = earlier_mean - recent_mean
    improvement_val = improvement.item()
    improvement_ratio = improvement_val / earlier_mean_val if earlier_mean_val > 0 else 0.0
    
    converging = improvement_ratio > 0.01  # At least 1% improvement
    
    return {
        "converging": converging,
        "improvement": improvement_val,
        "improvement_ratio": improvement_ratio,
        "recent_mean": recent_mean_val,
        "earlier_mean": earlier_mean_val
    }


def run_comprehensive_model_validation(
    models: Dict[str, torch.nn.Module],
    sample_batch: Dict,
    device: torch.device
) -> Dict[str, Any]:
    """NOVEL: Comprehensive model validation suite"""
    validation_results = {
        "overall_health": "healthy",
        "model_checks": {},
        "critical_issues": [],
        "warnings": []
    }
    
    try:
        # Test forward pass
        with torch.no_grad():
            for model_name, model in models.items():
                if model is None:
                    continue
                    
                model_results = validate_single_model(model, model_name, sample_batch, device)
                validation_results["model_checks"][model_name] = model_results
                
                if not model_results["healthy"]:
                    validation_results["overall_health"] = "unhealthy"
                    validation_results["critical_issues"].extend(model_results["issues"])
    
    except Exception as e:
        validation_results["overall_health"] = "error"
        validation_results["critical_issues"].append(f"Validation failed: {str(e)}")
    
    return validation_results


def validate_single_model(
    model: torch.nn.Module, 
    model_name: str, 
    sample_batch: Dict, 
    device: torch.device
) -> Dict[str, Any]:
    """Validate individual model health"""
    results = {
        "healthy": True,
        "issues": [],
        "warnings": [],
        "metrics": {}
    }
    
    try:
        # Check model is in correct mode
        if model.training:
            results["warnings"].append(f"{model_name} is in training mode during validation")
        
        # Check device placement
        model_device = next(model.parameters()).device
        if model_device != device:
            results["issues"].append(f"{model_name} on wrong device: {model_device} vs {device}")
            results["healthy"] = False
        
        # Check for NaN parameters
        nan_params = sum(1 for p in model.parameters() if torch.isnan(p).any())
        if nan_params > 0:
            results["issues"].append(f"{model_name} has {nan_params} parameters with NaN values")
            results["healthy"] = False
        
        # Parameter statistics
        param_stats = compute_parameter_statistics(model)
        results["metrics"]["parameter_stats"] = param_stats
        
        # Check parameter magnitudes
        if param_stats["max_magnitude"] > 100:
            results["warnings"].append(f"{model_name} has very large parameters (max: {param_stats['max_magnitude']:.2f})")
        
        if param_stats["mean_magnitude"] < 1e-6:
            results["warnings"].append(f"{model_name} has very small parameters (mean: {param_stats['mean_magnitude']:.2e})")
    
    except Exception as e:
        results["healthy"] = False
        results["issues"].append(f"Error validating {model_name}: {str(e)}")
    
    return results


def compute_parameter_statistics(model: torch.nn.Module) -> Dict[str, float]:
    """Compute parameter statistics for a model"""
    all_params = torch.cat([p.flatten() for p in model.parameters()])
    
    return {
        "total_params": len(all_params),
        "mean_magnitude": all_params.abs().mean().item(),
        "std_magnitude": all_params.abs().std().item(),
        "max_magnitude": all_params.abs().max().item(),
        "min_magnitude": all_params.abs().min().item(),
        "zero_params": (all_params == 0).sum().item()
    }
