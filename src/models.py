#!/usr/bin/env python3
"""
Neural network models for DreamBooth LoRA training
Contains NumericEncoder and CategoricalEncoder implementations (refined)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Union, Tuple, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Import MODEL_CONFIG to use the enhanced parameters
from config import MODEL_CONFIG


# -----------------------------------------------------------------------------#
# Helper classes for enhanced architectures
# -----------------------------------------------------------------------------#
class ResidualBlock(nn.Module):
    """Residual block with configurable activation and normalization."""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SelfAttentionBlock(nn.Module):
    """Self-attention block compatible with sequential models."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len, embed_dim] or [batch_size, embed_dim]
        if x.dim() == 2:
            # Add sequence dimension for attention
            x = x.unsqueeze(1)  # [batch_size, 1, embed_dim]
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Self-attention: query = key = value = x
        attn_out, _ = self.attention(x, x, x)
        
        # Residual connection and layer norm
        out = self.layer_norm(x + self.dropout(attn_out))
        
        if squeeze_output:
            out = out.squeeze(1)  # Back to [batch_size, embed_dim]
            
        return out


# -----------------------------------------------------------------------------#
# Helper: normalize names that encode_prompt might pass
# -----------------------------------------------------------------------------#
def _norm_encoder_key(s: str) -> str:
    s = (s or "").lower()
    if s in {"clip", "clip_l", "clip1", "clip-l"}:
        return "clip_l"
    if s in {"clip_g", "clip2", "clip-g"}:
        return "clip_g"
    if s in {"t5", "t5xxl", "t5-xxl"}:
        return "t5"
    # default to clip_l if unknown
    return "clip_l"


# -----------------------------------------------------------------------------#
# AdvancedParameterNormalizer
# -----------------------------------------------------------------------------#
class AdvancedParameterNormalizer(nn.Module):
    """
    Advanced parameter normalization with domain knowledge.

    Supports:
        - 'minmax'            : (x - min) / (max - min)
        - 'zscore'            : (x - mean) / std
        - 'zscore_robust'     : (x - median) / MAD_approx (via IQR)
        - 'log_minmax'        : minmax in log-space (safe-shifted if necessary)
        - 'minmax_log'        : log of minmax (safe)
    Robust outlier handling: IQR-based clipping before normalization.

    Buffers:
        running_mean, running_std, running_min, running_max, q25, q75

    NOTE: Always updates buffers in-place to preserve device & state dict integrity.
    """

    def __init__(
        self,
        normalization_type: str = "zscore",
        expected_range: Optional[Tuple[float, float]] = None,
        robust_outlier_handling: bool = False,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.normalization_type = normalization_type
        self.expected_range = expected_range
        self.robust_outlier_handling = robust_outlier_handling
        self.eps = float(eps)

        # Registered stats (scalars)
        self.register_buffer("running_mean", torch.tensor(0.0))
        self.register_buffer("running_std", torch.tensor(1.0))
        self.register_buffer("running_min", torch.tensor(0.0))
        self.register_buffer("running_max", torch.tensor(1.0))
        self.register_buffer("q25", torch.tensor(0.0))
        self.register_buffer("q75", torch.tensor(1.0))

    @torch.no_grad()
    def update_statistics(
        self,
        mean: float,
        std: float,
        min_val: float,
        max_val: float,
        q25: Optional[float] = None,
        q75: Optional[float] = None,
    ) -> None:
        """Update running statistics (in-place)."""
        device = self.running_mean.device
        dtype = self.running_mean.dtype

        self.running_mean.copy_(torch.tensor(float(mean), device=device, dtype=dtype))
        self.running_std.copy_(
            torch.tensor(max(self.eps, float(std)), device=device, dtype=dtype)
        )
        self.running_min.copy_(torch.tensor(float(min_val), device=device, dtype=dtype))
        self.running_max.copy_(torch.tensor(float(max_val), device=device, dtype=dtype))

        if q25 is not None and q75 is not None:
            self.q25.copy_(torch.tensor(float(q25), device=device, dtype=dtype))
            self.q75.copy_(torch.tensor(float(q75), device=device, dtype=dtype))
        else:
            # Normal-ish heuristic if quartiles not provided
            self.q25.copy_(self.running_mean - 0.675 * self.running_std)
            self.q75.copy_(self.running_mean + 0.675 * self.running_std)

    def _apply_expected_range(self, x: torch.Tensor) -> torch.Tensor:
        if self.expected_range is None:
            return x
        lo, hi = self.expected_range
        return x.clamp(min=float(lo), max=float(hi))

    def _safe_log_pair(
        self, x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Ensure x, lo, hi are strictly positive before log by shifting if needed.
        Returns log(x+), log(lo+), log(hi+).
        """
        eps = self.eps
        # Identify the minimum among x, lo, hi
        global_min = torch.min(torch.min(x.min(), lo), hi)
        shift = torch.clamp(eps - global_min, min=0.0)
        x_pos = x + shift
        lo_pos = lo + shift
        hi_pos = hi + shift
        return torch.log(x_pos + eps), torch.log(lo_pos + eps), torch.log(hi_pos + eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: 1D tensor [B] (called per-parameter in NumericEncoder)
        """
        # Optional domain clamp first
        x = self._apply_expected_range(x)

        # Optional robust pre-clipping
        if self.robust_outlier_handling:
            iqr = self.q75 - self.q25
            lower_bound = self.q25 - 1.5 * iqr
            upper_bound = self.q75 + 1.5 * iqr
            x = x.clamp(min=lower_bound.item(), max=upper_bound.item())

        if self.normalization_type == "minmax":
            denom = (self.running_max - self.running_min).clamp_min(self.eps)
            return (x - self.running_min) / denom

        elif self.normalization_type == "zscore":
            return (x - self.running_mean) / (self.running_std.clamp_min(self.eps))

        elif self.normalization_type == "zscore_robust":
            median = (self.q25 + self.q75) * 0.5
            mad_approx = (self.q75 - self.q25) / 1.35
            return (x - median) / (mad_approx.clamp_min(self.eps))

        elif self.normalization_type == "log_minmax":
            # Minmax performed in log-space
            log_x, log_min, log_max = self._safe_log_pair(x, self.running_min, self.running_max)
            denom = (log_max - log_min).clamp_min(self.eps)
            return (log_x - log_min) / denom

        elif self.normalization_type == "minmax_log":
            # Log of minmax (still safe if numerator becomes tiny)
            denom = (self.running_max - self.running_min).clamp_min(self.eps)
            mm = (x - self.running_min) / denom
            return torch.log(mm.clamp_min(self.eps))

        else:
            # 'identity' or unknown
            return x


# -----------------------------------------------------------------------------#
# NumericEncoder
# -----------------------------------------------------------------------------#
class NumericEncoder(nn.Module):
    """
    Maps continuous parameters {temperature, time, magnification} to a vector
    matching the hidden size of the target text encoder (per `encoder_type`).

    Now uses MODEL_CONFIG for enhanced architecture parameters.
    """

    def __init__(
        self,
        n_params: int = 3,
        param_order: Optional[List[str]] = None,
        out_dims: Optional[Dict[str, int]] = None,
        hidden: Optional[int] = None,
        dropout: Optional[float] = None,
        n_layers: Optional[int] = None,
        n_heads: Optional[int] = None,
        use_attention: bool = True,
        normalization_types: Optional[List[str]] = None,
        robust_outlier_handling: bool = True,
        expected_ranges: Optional[List[Optional[Tuple[float, float]]]] = None,
    ):
        super().__init__()
        
        # FIXED: Use MODEL_CONFIG parameters with fallbacks
        config = MODEL_CONFIG.get('numeric_encoder', {})
        
        # Override with config values
        if hidden is None:
            hidden = config.get('hidden_dim', 128)
        if dropout is None:
            dropout = config.get('dropout', 0.1)
        if n_layers is None:
            n_layers = config.get('n_layers', 2)
        if n_heads is None:
            n_heads = config.get('n_heads', 8)
            
        self.hidden_dim = hidden
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.use_layer_norm = config.get('layer_norm', True)
        self.use_residual = config.get('residual_connections', True)
        self.use_attention = use_attention and n_heads > 0
        
        # FIXED: Dynamic parameter configuration based on param_order
        if param_order is not None:
            self.param_order = list(param_order)
            self.n_params = len(self.param_order)
        else:
            # Fallback to legacy behavior
            self.param_order = ["temperature", "time", "magnification"]
            self.n_params = int(n_params)
        
        if out_dims is None:
            # Use config dimensions if available
            embed_dims = config.get('embed_dims', {"clip_l": 768, "clip_g": 1280, "t5": 4096})
            out_dims = embed_dims
        self.out_dims = out_dims

        # FIXED: Per-parameter advanced normalizers based on actual param count
        if normalization_types is None:
            normalization_types = ["zscore_robust"] * self.n_params
        if expected_ranges is None:
            expected_ranges = [None] * self.n_params

        # Ensure lists match parameter count
        if len(normalization_types) != self.n_params:
            logger.warning(f"normalization_types length {len(normalization_types)} != n_params {self.n_params}, using first or padding")
            normalization_types = (normalization_types * self.n_params)[:self.n_params]
        if len(expected_ranges) != self.n_params:
            expected_ranges = (expected_ranges * self.n_params)[:self.n_params]

        self.normalizers = nn.ModuleList(
            [
                AdvancedParameterNormalizer(
                    normalization_type=normalization_types[i],
                    expected_range=expected_ranges[i],
                    robust_outlier_handling=robust_outlier_handling,
                )
                for i in range(self.n_params)
            ]
        )

        # ENHANCED: Build deeper MLPs according to MODEL_CONFIG
        inp_dim = self.n_params * 2  # normalized values + mask
        
        self.mlps = nn.ModuleDict()
        for encoder_key, output_dim in out_dims.items():
            layers = []
            current_dim = inp_dim
            
            # Input projection
            layers.extend([
                nn.Linear(current_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout)
            ])
            current_dim = self.hidden_dim
            
            # Add layer normalization if specified
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(current_dim))
            
            # Multi-head attention layer if specified
            if self.use_attention and self.n_heads > 0:
                layers.append(SelfAttentionBlock(
                    embed_dim=current_dim,
                    num_heads=self.n_heads,
                    dropout=dropout
                ))
                if self.use_layer_norm:
                    layers.append(nn.LayerNorm(current_dim))
                layers.append(nn.Dropout(dropout))
            
            # Hidden layers according to n_layers config
            for i in range(max(1, self.n_layers - 2)):  # -2 for input and output layers
                if self.use_residual and i > 0:
                    # Add residual connection module
                    layers.append(ResidualBlock(current_dim, dropout))
                else:
                    layers.extend([
                        nn.Linear(current_dim, self.hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(dropout)
                    ])
                    if self.use_layer_norm:
                        layers.append(nn.LayerNorm(self.hidden_dim))
            
            # Output projection
            layers.append(nn.Linear(current_dim, output_dim))
            
            self.mlps[encoder_key] = nn.Sequential(*layers)

        # FIXED: Dynamic default dataset-level stats based on actual param count
        self.register_buffer("mean", torch.zeros(self.n_params, dtype=torch.float32))
        self.register_buffer("std", torch.ones(self.n_params, dtype=torch.float32))

        self._initialize_weights()
        self._seed_normalizers_with_defaults()
        
        # Log the enhanced architecture
        logger.info(f"Enhanced NumericEncoder: {self.n_params} params -> "
                   f"{self.hidden_dim}d hidden, {self.n_layers} layers, "
                   f"{self.n_heads} heads, attention={self.use_attention}")

    def _initialize_weights(self) -> None:
        """Weight initialization tuned for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)  # Smaller gain for stability
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                # Initialize attention weights
                for param in module.parameters():
                    if param.dim() > 1:
                        nn.init.xavier_uniform_(param, gain=0.1)

    @torch.no_grad()
    def _seed_normalizers_with_defaults(self) -> None:
        """Initialize normalizers with sensible stats so behavior is stable pre-fit."""
        for i in range(self.n_params):
            m = float(self.mean[i])
            s = float(self.std[i])
            self.normalizers[i].update_statistics(
                mean=m,
                std=max(1e-6, s),
                min_val=m - 3 * s,
                max_val=m + 3 * s,
            )

    @torch.no_grad()
    def update_param_stats(self, param_stats_dict: Dict[str, Dict[str, float]]) -> None:
        """
        Optionally update normalization stats from dataset param_stats.

        Expected keys per param: mean, std, min, max, q25, q75, count
        """
        applied_stats: Dict[str, Dict[str, float]] = {}
        for i, key in enumerate(self.param_order):
            stats = param_stats_dict.get(key, {})
            count = int(stats.get("count", 0))
            # Avoid adapting normalization from a single sparse sample.
            if count >= 2:
                mean = float(stats.get("mean", float(self.mean[i])))
                std = max(1e-6, float(stats.get("std", float(self.std[i]))))
                min_val = float(stats.get("min", mean - 3 * std))
                max_val = float(stats.get("max", mean + 3 * std))
                q25 = stats.get("q25", None)
                q75 = stats.get("q75", None)

                self.normalizers[i].update_statistics(
                    mean=mean, std=std, min_val=min_val, max_val=max_val, q25=q25, q75=q75
                )
                # keep buffers in-place
                self.mean[i].fill_(mean)
                self.std[i].fill_(std)
                applied_stats[key] = {"mean": mean, "std": std, "count": count}
            elif count > 0:
                logger.warning(
                    f"Skipping sparse normalization update for '{key}' (count={count})."
                )

        if applied_stats:
            logger.info(f"Updated NumericEncoder statistics: {applied_stats}")
        else:
            logger.info("NumericEncoder statistics unchanged (insufficient observed counts).")

    # ---- parsing helpers ----
    def _from_list_of_dicts(
        self, numerical_params: List[Dict[str, Optional[float]]], device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(numerical_params)
        X = torch.zeros(B, self.n_params, device=device, dtype=torch.float32)
        M = torch.zeros(B, self.n_params, device=device, dtype=torch.float32)
        for i, d in enumerate(numerical_params):
            for j, k in enumerate(self.param_order):
                v = d.get(k, None)
                if v is not None:
                    X[i, j] = float(v)
                    M[i, j] = 1.0
        return X, M

    def _from_dict_of_arrays(
        self,
        numerical_params: Dict[str, Union[List[Optional[float]], torch.Tensor]],
        device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        vals: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        B: Optional[int] = None
        for k in self.param_order:
            col = numerical_params.get(k, None)
            if isinstance(col, torch.Tensor):
                t = col.detach().to(device=device, dtype=torch.float32)
                if t.ndim == 0:
                    t = t.view(1)
                if B is None:
                    B = t.shape[0]
                elif t.shape[0] != B:
                    raise ValueError(f"Column '{k}' batch size {t.shape[0]} != {B}")
                vals.append(t)
                masks.append(~torch.isnan(t))
            else:
                arr = [float(v) if v is not None else float("nan") for v in (col or [])]
                t = torch.tensor(arr, device=device, dtype=torch.float32)
                if B is None:
                    B = len(arr)
                elif len(arr) != B:
                    raise ValueError(f"Column '{k}' batch size {len(arr)} != {B}")
                vals.append(t)
                masks.append(~torch.isnan(t))
        if B is None:
            raise ValueError("Empty numerical_params dict.")
        X = torch.stack(vals, dim=1)  # [B, N]
        M = torch.stack(masks, dim=1).float()
        # zero-out missing
        X = torch.where(M > 0, X, torch.zeros_like(X))
        return X, M

    def _from_tensor(self, numerical_params: torch.Tensor, device) -> Tuple[torch.Tensor, torch.Tensor]:
        t = numerical_params.detach().to(device).float()
        if t.ndim != 2:
            raise ValueError(f"numerical_params tensor must be [B, N], got {tuple(t.shape)}")
        if t.shape[1] == self.n_params:
            X = t
            M = (~torch.isnan(X)).float()
            X = torch.where(M > 0, X, torch.zeros_like(X))
            return X, M
        elif t.shape[1] == self.n_params * 2:
            X = t[:, :self.n_params]
            M = (t[:, self.n_params:] > 0).float()
            X = torch.where(M > 0, X, torch.zeros_like(X))
            return X, M
        else:
            raise ValueError(
                f"Unexpected numerical_params width: {t.shape[1]} "
                f"(expected {self.n_params} or {self.n_params * 2})"
            )

    def _from_tuple(self, tup: Tuple[torch.Tensor, torch.Tensor], device) -> Tuple[torch.Tensor, torch.Tensor]:
        X, M = tup
        X = X.detach().to(device).float()
        M = M.detach().to(device).float()
        if X.ndim != 2 or M.ndim != 2 or X.shape != M.shape or X.shape[1] != self.n_params:
            raise ValueError("Tuple (values, mask) must both be [B, n_params].")
        X = torch.where(M > 0, X, torch.zeros_like(X))
        return X, M

    def _to_values_and_mask(
        self,
        numerical_params: Union[
            List[Dict[str, Optional[float]]],
            Dict[str, Union[List[Optional[float]], torch.Tensor]],
            torch.Tensor,
            Tuple[torch.Tensor, torch.Tensor],
        ],
        device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(numerical_params, list):
            if len(numerical_params) == 0 or isinstance(numerical_params[0], dict):
                return self._from_list_of_dicts(numerical_params, device)
            raise ValueError("Unsupported list format for numerical_params.")
        if isinstance(numerical_params, dict):
            return self._from_dict_of_arrays(numerical_params, device)
        if isinstance(numerical_params, torch.Tensor):
            return self._from_tensor(numerical_params, device)
        if isinstance(numerical_params, tuple):
            return self._from_tuple(numerical_params, device)
        raise ValueError(f"Unsupported type for numerical_params: {type(numerical_params)}")

    def forward(
        self,
        numerical_params: Union[
            List[Dict[str, Optional[float]]],
            Dict[str, Union[List[Optional[float]], torch.Tensor]],
            torch.Tensor,
            Tuple[torch.Tensor, torch.Tensor],
        ],
        encoder_type: str = "clip_l",
        **_: Dict,
    ) -> torch.Tensor:
        key = _norm_encoder_key(encoder_type)
        if key not in self.mlps:
            key = next(iter(self.mlps.keys()))

        device = self.mean.device
        X, M = self._to_values_and_mask(numerical_params, device)  # [B, N], [B, N]

        # Per-parameter normalization
        Xn = torch.empty_like(X)
        for i in range(self.n_params):
            Xn[:, i] = self.normalizers[i](X[:, i])
        # Enforce missing-value masking after normalization to prevent leakage/exploding
        # values when stats are sparse or shifted.
        Xn = torch.where(M > 0, Xn, torch.zeros_like(Xn))

        # Concatenate with mask
        inp = torch.cat([Xn, M], dim=1)  # [B, 2N]
        return self.mlps[key](inp)       # [B, D]


# -----------------------------------------------------------------------------#
# CategoricalEncoder
# -----------------------------------------------------------------------------#
class _NullPerEncoderEmbedding(nn.Module):
    """Returns a learned per-encoder 'null' vector, broadcast across the batch."""

    def __init__(self, out_dims: Dict[str, int]):
        super().__init__()
        self.params = nn.ParameterDict({k: nn.Parameter(torch.zeros(d)) for k, d in out_dims.items()})

    def forward(self, B: int, key: str) -> torch.Tensor:
        v = self.params[key]
        return v.unsqueeze(0).expand(B, v.shape[0])


class CategoricalEncoder(nn.Module):
    """
    Maps categorical conditions to a vector matching the hidden size of the target text encoder.

    Now uses MODEL_CONFIG for enhanced architecture parameters.
    """

    def __init__(
        self,
        categories: Dict[str, Sequence[str]],
        out_dims: Optional[Dict[str, int]] = None,
        cat_embed_dim: Optional[int] = None,
        dropout: Optional[float] = None,
        hidden_dim: Optional[int] = None,
        n_layers: Optional[int] = None,
        n_heads: Optional[int] = None,
        use_positional_encoding: Optional[bool] = None,
    ):
        super().__init__()
        
        # FIXED: Use MODEL_CONFIG parameters with fallbacks
        config = MODEL_CONFIG.get('categorical_encoder', {})
        
        # Override with config values
        if cat_embed_dim is None:
            cat_embed_dim = config.get('embedding_dim', 64)
        if dropout is None:
            dropout = config.get('dropout', 0.1)
        if hidden_dim is None:
            hidden_dim = config.get('hidden_dim', 512)
        if n_layers is None:
            n_layers = config.get('n_layers', 2)
        if n_heads is None:
            n_heads = config.get('n_heads', 8)
        if use_positional_encoding is None:
            use_positional_encoding = config.get('use_positional_encoding', False)
            
        self.cat_embed_dim = cat_embed_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.use_positional_encoding = use_positional_encoding
        self.use_attention = n_heads > 0
        
        if out_dims is None:
            # Use config dimensions if available
            embed_dims = config.get('embed_dims', {"clip_l": 768, "clip_g": 1280, "t5": 4096})
            out_dims = embed_dims
        self.out_dims = out_dims

        self.categories = {k: list(v) for k, v in categories.items()}
        self.cat_keys = list(self.categories.keys())

        # Build vocab index for each category (reserve 0 for PAD/UNK)
        self.vocabs: Dict[str, Dict[str, int]] = {}
        self.embeds = nn.ModuleDict()
        for cat_key, values in self.categories.items():
            vocab = {v: i + 1 for i, v in enumerate(values)}  # 1..N
            self.vocabs[cat_key] = vocab
            self.embeds[cat_key] = nn.Embedding(
                num_embeddings=len(values) + 1,  # +PAD
                embedding_dim=self.cat_embed_dim,
                padding_idx=0,
            )

        self.concat_dim = self.cat_embed_dim * len(self.cat_keys)

        if self.concat_dim > 0:
            # ENHANCED: Build deeper projection networks according to MODEL_CONFIG
            self.proj = nn.ModuleDict()
            
            for encoder_key, output_dim in out_dims.items():
                layers = []
                current_dim = self.concat_dim
                
                # Input projection
                layers.extend([
                    nn.Linear(current_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout)
                ])
                current_dim = self.hidden_dim
                
                # Add positional encoding if specified
                if self.use_positional_encoding:
                    # Simple learned positional embeddings for categories
                    self.pos_embed = nn.Parameter(torch.zeros(1, len(self.cat_keys), self.cat_embed_dim))
                
                # Multi-head attention layer if specified (FIXED: Use SelfAttentionBlock)
                if self.use_attention and self.n_heads > 0:
                    layers.append(SelfAttentionBlock(
                        embed_dim=current_dim,
                        num_heads=self.n_heads,
                        dropout=dropout
                    ))
                    layers.extend([
                        nn.LayerNorm(current_dim),
                        nn.Dropout(dropout)
                    ])
                
                # Hidden layers according to n_layers config
                for i in range(max(1, self.n_layers - 2)):  # -2 for input and output layers
                    layers.extend([
                        nn.Linear(current_dim, self.hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(dropout),
                        nn.LayerNorm(self.hidden_dim)
                    ])
                
                # Output projection
                layers.append(nn.Linear(current_dim, output_dim))
                
                self.proj[encoder_key] = nn.Sequential(*layers)
                
            self.null_fallback: Optional[_NullPerEncoderEmbedding] = None
        else:
            # If no categories are defined, use a learned per-encoder null vector
            self.proj = nn.ModuleDict()  # unused
            self.null_fallback = _NullPerEncoderEmbedding(out_dims)

        self._initialize_weights()
        
        # Log the enhanced architecture
        logger.info(f"Enhanced CategoricalEncoder: {len(self.cat_keys)} categories -> "
                   f"{self.hidden_dim}d hidden, {self.n_layers} layers, "
                   f"{self.n_heads} heads, pos_encoding={self.use_positional_encoding}")

    def _initialize_weights(self) -> None:
        """Advanced weight initialization."""
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                with torch.no_grad():
                    module.weight.data[0].fill_(0)  # Padding/unknown token remains zero
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ---- parsing helpers ----
    def _from_list_of_dicts(
        self, categorical_params: List[Dict[str, Optional[str]]], device
    ) -> torch.Tensor:
        B = len(categorical_params)
        C = len(self.cat_keys)
        idx_mat = torch.zeros(B, C, dtype=torch.long, device=device)
        for i, d in enumerate(categorical_params):
            for j, cat_key in enumerate(self.cat_keys):
                val = d.get(cat_key, None)
                if isinstance(val, int):
                    idx_mat[i, j] = max(0, int(val))
                elif isinstance(val, str):
                    # idx_mat[i, j] = self.vocabs[cat_key].get(val, 0)
                    # FIXED: Complete the string processing
                    vocab = self.vocabs.get(cat_key, {})
                    idx_mat[i, j] = vocab.get(val, 0)  # 0 for unknown/PAD
                else:
                    idx_mat[i, j] = 0
        return idx_mat

    def _from_dict_of_arrays(
        self, categorical_params: Dict[str, Union[List[Optional[str]], torch.Tensor]], device
    ) -> torch.Tensor:
        cols: List[torch.Tensor] = []
        B: Optional[int] = None
        for cat_key in self.cat_keys:
            col = categorical_params.get(cat_key, None)
            if isinstance(col, torch.Tensor):
                t = col.detach().to(device)
                if t.ndim == 0:
                    t = t.view(1)
                if t.dtype in (torch.int32, torch.int64):
                    idxs = t.long().clamp_min(0)
                else:
                    # cannot parse string tensors -> PAD
                    idxs = torch.zeros_like(t, dtype=torch.long)
                if B is None:
                    B = idxs.shape[0]
                elif idxs.shape[0] != B:
                    raise ValueError(f"Category '{cat_key}' batch size {idxs.shape[0]} != {B}")
                cols.append(idxs)
            else:
                # list-like of strings/ints
                arr: List[int] = []
                for v in (col or []):
                    if isinstance(v, int):
                        arr.append(max(0, v))
                    elif isinstance(v, str):
                        arr.append(self.vocabs[cat_key].get(v, 0))
                    else:
                        arr.append(0)
                idxs = torch.tensor(arr, device=device, dtype=torch.long)
                if B is None:
                    B = len(arr)
                elif len(arr) != B:
                    raise ValueError(f"Category '{cat_key}' batch size {len(arr)} != {B}")
                cols.append(idxs)
        if B is None:
            raise ValueError("Empty categorical_params dict.")
        return torch.stack(cols, dim=1)  # [B, C]

    def _from_tensor(self, categorical_params: torch.Tensor, device) -> torch.Tensor:
        t = categorical_params.detach().to(device).long()
        C = len(self.cat_keys)
        if t.ndim != 2 or t.shape[1] != C:
            raise ValueError(f"categorical_params tensor must be [B, {C}], got {tuple(t.shape)}")
        return t.clamp_min(0)

    def _to_index_matrix(
        self,
        categorical_params: Union[
            List[Dict[str, Optional[str]]],
            Dict[str, Union[List[Optional[str]], torch.Tensor]],
            torch.Tensor,
        ],
        device,
    ) -> torch.Tensor:
        if isinstance(categorical_params, list):
            if len(categorical_params) == 0 or isinstance(categorical_params[0], dict):
                return self._from_list_of_dicts(categorical_params, device)
            raise ValueError("Unsupported list format for categorical_params.")
        if isinstance(categorical_params, dict):
            return self._from_dict_of_arrays(categorical_params, device)
        if isinstance(categorical_params, torch.Tensor):
            return self._from_tensor(categorical_params, device)
        raise ValueError(f"Unsupported type for categorical_params: {type(categorical_params)}")

    def forward(
        self,
        categorical_params: Union[
            List[Dict[str, Optional[str]]],
            Dict[str, Union[List[Optional[str]], torch.Tensor]],
            torch.Tensor,
        ],
        encoder_type: str = "clip_l",
        **_: Dict,
    ) -> torch.Tensor:
        key = _norm_encoder_key(encoder_type)
        if self.concat_dim == 0:
            # No categories: return learned per-encoder null vector
            if self.null_fallback is None:
                raise RuntimeError("Null fallback embedding not initialized.")
            # Infer batch size from input
            if isinstance(categorical_params, torch.Tensor):
                B = categorical_params.shape[0]
            elif isinstance(categorical_params, list):
                B = len(categorical_params)
            elif isinstance(categorical_params, dict):
                # take len of the first present column, else 1
                B = 1
                for v in categorical_params.values():
                    if isinstance(v, torch.Tensor):
                        B = int(v.shape[0]) if v.ndim > 0 else 1
                        break
                    if isinstance(v, list):
                        B = len(v)
                        break
            else:
                B = 1
            if key not in self.null_fallback.params:
                key = next(iter(self.null_fallback.params.keys()))
            return self.null_fallback(B, key)

        if key not in self.proj:
            key = next(iter(self.proj.keys()))

        device = next(self.parameters()).device
        idx_mat = self._to_index_matrix(categorical_params, device)  # [B, C]

        # embed each category and concatenate
        pieces: List[torch.Tensor] = []
        for j, cat_key in enumerate(self.cat_keys):
            emb_layer = self.embeds[cat_key]
            # Clamp to valid vocab range to avoid embedding index errors from noisy labels.
            max_idx = len(self.vocabs[cat_key])  # values are indexed from 1..N, 0 is PAD/UNK
            idxs = idx_mat[:, j].clamp(min=0, max=max_idx)
            pieces.append(emb_layer(idxs))  # [B, E]
        concat = torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]  # [B, E*C]

        return self.proj[key](concat)  # [B, D]
