"""
Unified task decoder.

Map contextual states to numerical predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TrajCognStylePredictor(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int = 256, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)


class UnifiedDecoder(nn.Module):
    """Decode task-specific outputs from the shared representation."""

    def __init__(
        self,
        d_model: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        use_task_specific_predictor: bool = False,
        predictor_style: str = 'default',
        use_bigcity_tte_head: bool = False,
        use_bigcity_dp_head: bool = False,
        use_tte_dual_branch: bool = False,
        use_tte_residual: bool = False,
        use_tail_readout: bool = False,
        tail_readout_k: int = 4,
        tail_readout_scale: float = 0.5,
        tte_macro_context_dim: int = 6,
        road_vocab_size: int = 6000,
        time_reg_dim: int = 6,
        tte_semantic_num_buckets: int = 7,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_task_specific_predictor = use_task_specific_predictor
        self.predictor_style = predictor_style
        self.use_bigcity_tte_head = use_bigcity_tte_head
        self.use_bigcity_dp_head = use_bigcity_dp_head
        self.tail_k = int(tail_readout_k)
        self.use_tail_readout = use_tail_readout
        self.tail_readout_scale = float(tail_readout_scale)
        self.use_tte_dual_branch = use_tte_dual_branch
        self.use_tte_residual = use_tte_residual
        self.tte_macro_context_dim = tte_macro_context_dim
        self.road_vocab_size = road_vocab_size
        self.time_reg_dim = time_reg_dim
        self.tte_semantic_num_buckets = tte_semantic_num_buckets

        self.shared_readout = nn.Sequential(
            nn.Linear(d_model * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.bigcity_tte_fusion = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigcity_tte_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.bigcity_dp_fusion = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigcity_dp_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.road_class_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, road_vocab_size),
        )
        self.time_reg_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, time_reg_dim),
        )
        self.tte_semantic_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, tte_semantic_num_buckets + 1),
        )
        self.tte_semantic_fused_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, tte_semantic_num_buckets + 1),
        )
        self.tte_physical_encoder = nn.Sequential(
            nn.LayerNorm(tte_macro_context_dim),
            nn.Linear(tte_macro_context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.tte_dual_head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + hidden_dim),
            nn.Linear(d_model * 2 + hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.tte_physical_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.tte_residual_head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + hidden_dim),
            nn.Linear(d_model * 2 + hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.tail_context_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tail_readout_gate = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Sigmoid(),
        )
        self.tail_readout_norm = nn.LayerNorm(d_model)
        # Start tail fusion conservatively; the gate can grow when tail semantics help.
        nn.init.constant_(self.tail_readout_gate[3].bias, -1.0)

        if use_task_specific_predictor:
            if predictor_style == 'trajcogn':
                self.task_context_proj = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.Tanh(),
                )
                self.predictor_norm = nn.LayerNorm(d_model)
                self.reg_head = TrajCognStylePredictor(d_model, 1, hidden_size=hidden_dim, dropout=dropout)
                self.coord_head = TrajCognStylePredictor(d_model, 2, hidden_size=hidden_dim, dropout=dropout)
                self.dp_head = TrajCognStylePredictor(d_model, 2, hidden_size=hidden_dim, dropout=dropout)
            elif predictor_style == 'tte_strong':
                self.task_context_proj = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.Tanh(),
                )
                self.predictor_norm = nn.LayerNorm(d_model)
                self.tte_fusion = nn.Sequential(
                    nn.LayerNorm(d_model * 5),
                    nn.Linear(d_model * 5, hidden_dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 4, d_model),
                    nn.Tanh(),
                )
                self.tte_tail_gate = nn.Sequential(
                    nn.Linear(d_model * 2, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, d_model),
                    nn.Sigmoid(),
                )
                self.reg_head = TrajCognStylePredictor(d_model, 1, hidden_size=hidden_dim * 2, dropout=dropout)
                self.coord_head = nn.Sequential(
                    nn.Linear(d_model * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2)
                )
                self.dp_head = nn.Sequential(
                    nn.Linear(d_model * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim // 2, 2)
                )
            else:
                fusion_dim = d_model * 2
                self.coord_head = nn.Sequential(
                    nn.Linear(fusion_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2)
                )
                self.dp_head = nn.Sequential(
                    nn.Linear(fusion_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim // 2, 2)
                )
                if predictor_style == 'tte_v1':
                    tte_in_dim = d_model * 4
                    self.tte_readout = nn.Sequential(
                        nn.LayerNorm(tte_in_dim),
                        nn.Linear(tte_in_dim, hidden_dim * 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                    self.reg_head = nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim // 2, 1)
                    )
                elif predictor_style == 'tte_v2':
                    tte_in_dim = d_model * 5
                    self.tte_readout = nn.Sequential(
                        nn.LayerNorm(tte_in_dim),
                        nn.Linear(tte_in_dim, hidden_dim * 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                    self.reg_head = nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim // 2, 1)
                    )
                else:
                    self.reg_head = nn.Sequential(
                        nn.Linear(fusion_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim // 2, 1)
                    )
        else:
            self.reg_head = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )
            self.coord_head = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2)
            )
            self.dp_head = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2)
            )

    @staticmethod
    def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(hidden.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom

    @staticmethod
    def _masked_max(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = hidden.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))
        out = masked.max(dim=1).values
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))

    def _masked_tail_mean(self, hidden: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
        outputs = []
        for i in range(hidden.size(0)):
            valid_hidden = hidden[i][mask[i]]
            if valid_hidden.numel() == 0:
                outputs.append(torch.zeros(hidden.size(-1), device=hidden.device, dtype=hidden.dtype))
            else:
                outputs.append(valid_hidden[-k:].mean(dim=0))
        return torch.stack(outputs, dim=0)

    def _collect_semantic_features(self, traj_hidden: Optional[torch.Tensor], traj_token_mask: Optional[torch.Tensor],
                                   num_virtual_anchors: int) -> Optional[dict]:
        if traj_hidden is None or traj_hidden.numel() == 0:
            return None
        if traj_token_mask is None:
            traj_token_mask = torch.ones(traj_hidden.shape[:2], device=traj_hidden.device, dtype=torch.bool)
        anchor_len = min(max(int(num_virtual_anchors), 0), traj_hidden.shape[1])
        if anchor_len > 0:
            anchor_hidden = traj_hidden[:, :anchor_len, :]
            anchor_mask = traj_token_mask[:, :anchor_len]
            segment_hidden = traj_hidden[:, anchor_len:, :]
            segment_mask = traj_token_mask[:, anchor_len:]
            anchor_mean = self._masked_mean(anchor_hidden, anchor_mask)
            if segment_hidden.shape[1] == 0:
                segment_hidden, segment_mask = traj_hidden, traj_token_mask
        else:
            anchor_mean = self._masked_mean(traj_hidden, traj_token_mask)
            segment_hidden, segment_mask = traj_hidden, traj_token_mask
        seg_mean = self._masked_mean(segment_hidden, segment_mask)
        seg_max = self._masked_max(segment_hidden, segment_mask)
        tail_mean = self._masked_tail_mean(segment_hidden, segment_mask, self.tail_k)
        fused = torch.cat([anchor_mean, seg_mean, seg_max], dim=-1)
        return {
            'anchor_mean': anchor_mean,
            'seg_mean': seg_mean,
            'seg_max': seg_max,
            'tail_mean': tail_mean,
            'global_semantic': self.shared_readout(fused),
        }

    def forward(self, hidden_states: torch.Tensor, task: str, placeholder_idx: int,
                traj_start: Optional[int] = None, traj_end: Optional[int] = None,
                traj_token_mask: Optional[torch.Tensor] = None,
                num_virtual_anchors: int = 0,
                macro_context: Optional[torch.Tensor] = None,
                tte_baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        task_hidden = hidden_states[:, placeholder_idx, :]
        traj_hidden = None
        semantic = None

        if traj_start is not None and traj_end is not None and traj_end > traj_start:
            traj_hidden = hidden_states[:, traj_start:traj_end, :]
        if (self.use_task_specific_predictor or self.use_bigcity_tte_head or self.use_tail_readout) and traj_hidden is not None:
            semantic = self._collect_semantic_features(traj_hidden, traj_token_mask, num_virtual_anchors)

        if self.use_tail_readout and semantic is not None and task in ['tte', 'regression', 'interpolation', 'dp']:
            tail_context = self.tail_context_proj(semantic['tail_mean'])
            tail_gate = self.tail_readout_gate(torch.cat([task_hidden, tail_context], dim=-1))
            tail_delta = tail_context - task_hidden
            task_hidden = self.tail_readout_norm(task_hidden + self.tail_readout_scale * tail_gate * tail_delta)

        if self.use_task_specific_predictor:
            if semantic is None:
                semantic = {
                    'anchor_mean': task_hidden,
                    'seg_mean': task_hidden,
                    'seg_max': task_hidden,
                    'tail_mean': task_hidden,
                    'global_semantic': task_hidden,
                }
            global_semantic = semantic['global_semantic']

            if self.predictor_style == 'trajcogn':
                predictor_input = self.predictor_norm(global_semantic + self.task_context_proj(task_hidden))
                if task in ['tte', 'regression']:
                    return self.reg_head(predictor_input)
                if task == 'interpolation':
                    return self.coord_head(predictor_input)
                if task == 'dp':
                    return self.dp_head(predictor_input)
                if task in ['search', 'retrieval', 'embedding', 'reconstruction']:
                    return F.normalize(predictor_input, p=2, dim=-1)
                raise ValueError(f"Unknown task: {task}")

            if self.predictor_style == 'tte_strong' and task in ['tte', 'regression']:
                fusion_input = torch.cat([
                    task_hidden,
                    semantic['anchor_mean'],
                    semantic['seg_mean'],
                    semantic['seg_max'],
                    semantic['tail_mean'],
                ], dim=-1)
                fused_context = self.tte_fusion(fusion_input)
                tail_gate = self.tte_tail_gate(torch.cat([task_hidden, semantic['tail_mean']], dim=-1))
                predictor_input = self.predictor_norm(
                    global_semantic + fused_context + tail_gate * self.task_context_proj(task_hidden)
                )
                return self.reg_head(predictor_input)

            if self.predictor_style == 'tte_v1' and task in ['tte', 'regression']:
                predictor_input = torch.cat([
                    task_hidden,
                    semantic['anchor_mean'],
                    semantic['seg_mean'],
                    semantic['seg_max'],
                ], dim=-1)
                return self.reg_head(self.tte_readout(predictor_input))

            if self.predictor_style == 'tte_v2' and task in ['tte', 'regression']:
                predictor_input = torch.cat([
                    task_hidden,
                    semantic['anchor_mean'],
                    semantic['seg_mean'],
                    semantic['seg_max'],
                    semantic['tail_mean'],
                ], dim=-1)
                return self.reg_head(self.tte_readout(predictor_input))

            fused_hidden = torch.cat([task_hidden, global_semantic], dim=-1)
            if task == 'road_id':
                return self.road_class_head(global_semantic)
            if task == 'time_reg':
                if traj_hidden is None:
                    raise ValueError('time_reg requires trajectory hidden states')
                return self.time_reg_head(traj_hidden)
            if task == 'tte_semantic':
                return self.tte_semantic_fused_head(fused_hidden)
            if task in ['tte', 'regression']:
                if self.use_bigcity_tte_head:
                    return self.bigcity_tte_head(self.bigcity_tte_fusion(fused_hidden))
                if self.use_tte_dual_branch and macro_context is not None:
                    physical_hidden = self.tte_physical_encoder(macro_context)
                    fusion_input = torch.cat([fused_hidden, physical_hidden], dim=-1)
                    if self.use_tte_residual:
                        base_pred = self.tte_physical_head(physical_hidden)
                        residual = self.tte_residual_head(fusion_input)
                        return base_pred + residual
                    return self.tte_dual_head(fusion_input)
                return self.reg_head(fused_hidden)
            if task == 'interpolation':
                return self.coord_head(fused_hidden)
            if task == 'dp':
                if self.use_bigcity_dp_head:
                    return self.bigcity_dp_head(self.bigcity_dp_fusion(fused_hidden))
                return self.dp_head(fused_hidden)
            if task in ['search', 'retrieval', 'embedding', 'reconstruction']:
                return F.normalize(global_semantic, p=2, dim=-1)
            raise ValueError(f"Unknown task: {task}")

        if task in ['tte', 'regression']:
            if self.use_bigcity_tte_head:
                global_semantic = semantic['global_semantic'] if semantic is not None else task_hidden
                fused_hidden = torch.cat([task_hidden, global_semantic], dim=-1)
                output = self.bigcity_tte_head(self.bigcity_tte_fusion(fused_hidden))
            if self.use_tte_dual_branch and macro_context is not None:
                semantic_hidden = torch.cat([task_hidden, task_hidden], dim=-1)
                physical_hidden = self.tte_physical_encoder(macro_context)
                fusion_input = torch.cat([semantic_hidden, physical_hidden], dim=-1)
                if self.use_tte_residual:
                    base_pred = self.tte_physical_head(physical_hidden)
                    if tte_baseline is not None:
                        base_pred = base_pred + tte_baseline.view(-1, 1)
                    output = base_pred + self.tte_residual_head(fusion_input)
                else:
                    output = self.tte_dual_head(fusion_input)
            elif not self.use_bigcity_tte_head:
                output = self.reg_head(task_hidden)
        elif task == 'road_id':
            output = self.road_class_head(task_hidden)
        elif task == 'time_reg':
            if traj_start is None or traj_end is None or traj_end <= traj_start:
                raise ValueError('time_reg requires valid trajectory span')
            output = self.time_reg_head(hidden_states[:, traj_start:traj_end, :])
        elif task == 'tte_semantic':
            if semantic is not None:
                global_semantic = semantic['global_semantic']
                fused_hidden = torch.cat([task_hidden, global_semantic], dim=-1)
                output = self.tte_semantic_fused_head(fused_hidden)
            else:
                output = self.tte_semantic_head(task_hidden)
        elif task == 'interpolation':
            output = self.coord_head(task_hidden)
        elif task == 'dp':
            if self.use_bigcity_dp_head:
                global_semantic = semantic['global_semantic'] if semantic is not None else task_hidden
                fused_hidden = torch.cat([task_hidden, global_semantic], dim=-1)
                output = self.bigcity_dp_head(self.bigcity_dp_fusion(fused_hidden))
            else:
                output = self.dp_head(task_hidden)
        elif task in ['search', 'retrieval', 'embedding', 'reconstruction']:
            output = F.normalize(task_hidden, p=2, dim=-1)
        else:
            raise ValueError(f"Unknown task: {task}")
        return output
