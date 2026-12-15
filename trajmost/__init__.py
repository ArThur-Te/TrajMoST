"""Public tensor API. All inputs must already be prepared for their task."""

import torch
from torch.nn import functional as F

from .model import TrajMoST

_TASKS = {"DP": "dp", "TTE": "tte", "REC": "interpolation"}


def build_model(backbone, device="cpu"):
    """Load local GPT-2 weights and train adapters, not base parameters."""
    model = TrajMoST(
        llm_path=str(backbone),
        device=str(device),
        num_layers=12,
        tokenization_mode='dynamic_multiscale_changepoint',
        dt_feature_mode='basic',
        dt_encoder_variant='motion_v2',
        use_dt_geometric_features=False,
        use_dt_minmax=False,
        use_segment_adapter=True,
        segment_adapter_mode='transformer',
        use_cross_readout=True,
        use_point_context_tokens=True,
        point_detail_stride=9999,
        point_detail_tail_k=0,
        use_task_specific_predictor=True,
        use_tail_readout=True,
        tail_readout_k=8,
        tail_readout_scale=0.25,
        use_semantic_residual_decoder=True,
        semantic_residual_scale=150.0,
        llm_bypass_init_gate=-4.0,
        llm_residual_scale=0.0,
        llm_residual_init_bias=-4.0,
        use_motion_event_semantics=True,
        motion_event_temperature=0.5,
        motion_event_residual=0.16,
        use_motion_event_llm_readout=True,
        motion_event_readout_scale=120.0,
        motion_event_readout_init_bias=-1.5,
        use_semantic_event_tokens=True,
        semantic_event_token_scale=0.35,
        llm_boundary_feedback_scale=0.2,
        use_road_structure_encoder=True,
        road_structure_mode='gated',
        road_gate_scale=0.3,
        num_semantic_anchors=8,
        semantic_anchor_temperature=0.35,
        lora_r=16,
        token_lengths=[1, 2, 4, 8],
        min_segment_len=1,
        max_segment_len=8,
        tail_fine_k=8,
        anchor_peak_compression_weight=0.18,
        anchor_peak_length_penalty=0.08,
        anchor_peak_short_bias=0.18,
        anchor_peak_strong_bonus=0.4,
        anchor_peak_strong_min_len=1,
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("gpt2" not in name or "lora" in name.lower())
    return model.to(device)


def predict(model, points, task):
    """Return displacement or travel time and auxiliary model outputs."""
    if task not in _TASKS:
        raise ValueError("Expected DP, TTE or REC")
    if points.ndim != 3 or points.size(-1) != 12 or points.size(1) < 2:
        raise ValueError("Expected a [batch, time >= 2, 12] trajectory tensor")
    return model(points, task=_TASKS[task])


def objective(outputs, target, task, *, tte_loss="mse"):
    """Combine per-task regression and supervised boundary scores."""
    if task not in _TASKS or tte_loss not in ("mse", "huber"):
        raise ValueError("Invalid task or TTE loss")
    estimate = outputs["output"]
    if task == "TTE":
        estimate = estimate.reshape(-1)
    if target.shape != estimate.shape:
        raise ValueError(f"Expected target shape {estimate.shape}, got {target.shape}")
    if task == "TTE" and tte_loss == "huber":
        loss = F.huber_loss(estimate, target, delta=120.0)
    else:
        loss = F.mse_loss(estimate, target)
    return loss + 0.015 * outputs["boundary_loss"]
