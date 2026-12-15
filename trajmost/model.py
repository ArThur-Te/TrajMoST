"""TrajMoST motion encoding, event fusion and sequence readout."""
import os
import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2Tokenizer
from peft import LoraConfig, TaskType, get_peft_model
from typing import Dict, Optional

from .dynamic_tokenizer import DynamicTokenizer
from .task_prompts import TaskPromptEncoder
from .unified_decoder import UnifiedDecoder
from .text_reprogrammer import PrimitiveLanguageBridge


class TrajMoST(nn.Module):
    """
    TrajMoST encodes motion primitives and predicts task-specific outputs.

    Ablation switches:
        use_dynamic_tokenization: Disable to represent individual points as tokens.
        use_lora: Adapt the backbone with low-rank updates.
    """

    def __init__(
        self,
        # Model dimensions
        hidden_dim: int = 128,
        d_model: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,

        # Ablation switches
        use_dynamic_tokenization: bool = True,
        tokenization_mode: str = None,
        fixed_token_length: int = None,
        dt_feature_mode: str = 'enhanced',
        dt_encoder_variant: str = 'stats',
        use_masked_dt_stats: bool = True,
        use_dt_geometric_features: bool = True,
        use_dt_minmax: bool = True,
        use_segment_adapter: bool = False,
        segment_adapter_layers: int = 2,
        segment_adapter_heads: int = 2,
        reprogrammer_type: str = 'linear',
        use_change_score: bool = True,
        use_length_smoothing: bool = True,
        use_stat_features: bool = True,
        motion_use_relative_features: bool = True,
        motion_use_max_pool: bool = True,
        segment_adapter_mode: str = 'mamba',
        use_contextual_prompts: bool = False,
        retrieval_prompt_task: Optional[str] = None,
        use_cross_readout: bool = False,
        cross_readout_heads: int = 4,
        use_llm_query_tokens: bool = False,
        num_llm_query_tokens: int = 4,
        use_point_context_tokens: bool = False,
        point_context_k: int = 16,
        use_point_detail_tokens: bool = False,
        point_detail_stride: int = 4,
        point_detail_tail_k: int = 32,
        use_dual_path_point_backbone: bool = False,
        dual_path_point_stride: int = 1,
        drop_tokenized_segment_path: bool = False,
        motion_use_attention_pool: bool = False,
        use_virtual_anchors: bool = False,
        num_virtual_anchors: int = 4,
        use_task_specific_predictor: bool = False,
        task_predictor_style: str = 'default',
        use_macro_context_prompt: bool = False,
        macro_context_dim: int = 6,
        macro_prompt_len: int = 2,
        use_tte_dual_branch: bool = False,
        use_tte_residual: bool = False,
        use_tail_readout: bool = False,
        tail_readout_k: int = 4,
        tail_readout_scale: float = 0.5,
        use_segment_residual_readout: bool = False,
        segment_residual_scale: float = 0.25,
        segment_residual_init_bias: float = -2.0,
        use_semantic_residual_decoder: bool = False,
        semantic_residual_scale: float = 1.0,
        semantic_residual_init_bias: float = -1.5,
        use_endpoint_dp_prior: bool = False,
        endpoint_prior_tail_k: int = 2,
        endpoint_prior_steps: float = 5.0,
        endpoint_prior_residual_scale: float = 1.0,
        endpoint_prior_gate_bias: float = -1.0,
        use_bigcity_tte_style: bool = False,
        bigcity_tte_prompt_text: str = 'Predict the travel time of the trajectory, regress the remaining arrival time corresponding to the observed trajectory.',
        use_bigcity_dp_style: bool = False,
        bigcity_dp_prompt_text: str = 'Predict the destination of the trajectory, regress the final displacement corresponding to the observed trajectory.',
        use_llm_backbone: bool = True,
        use_llm_bypass_fusion: bool = False,
        llm_bypass_init_gate: float = -2.0,
        use_llm_residual_verifier: bool = False,
        llm_residual_scale: float = 0.25,
        llm_residual_init_bias: float = -3.0,
        use_motion_event_semantics: bool = False,
        num_motion_events: int = 8,
        motion_event_temperature: float = 0.7,
        motion_event_residual: float = 0.35,
        use_motion_event_llm_readout: bool = False,
        motion_event_readout_scale: float = 0.25,
        motion_event_readout_init_bias: float = -3.0,
        use_llm_semantic_teacher: bool = False,
        use_motion_event_token_fusion: bool = True,
        use_motion_event_llm_fusion: bool = True,
        use_semantic_event_tokens: bool = False,
        semantic_event_token_scale: float = 0.5,
        use_semantic_llm_grounding: bool = False,
        use_llm_boundary_feedback: bool = False,
        llm_boundary_feedback_scale: float = 0.5,
        use_road_structure_encoder: bool = False,
        road_structure_mode: str = 'concat',
        road_structure_feature_mode: str = 'road',
        road_gate_scale: float = 1.0,
        road_gate_tail_k: int = 0,
        use_multiscale_fusion: bool = False,
        multiscale_fusion_heads: int = 4,
        multiscale_fusion_scale: float = 0.5,
        num_semantic_anchors: int = 12,
        semantic_anchor_temperature: float = 0.7,
        semantic_anchor_residual: float = 0.5,
        road_vocab_size: int = 6000,
        time_reg_dim: int = 6,
        tte_semantic_num_buckets: int = 7,

        # Tokenization
        token_lengths: list = None,
        min_segment_len: Optional[int] = None,
        max_segment_len: Optional[int] = None,
        tail_fine_k: int = 0,
        tail_fine_length: int = 1,
        anchor_peak_compression_weight: float = 0.45,
        anchor_peak_length_penalty: float = 0.04,
        anchor_peak_short_bias: float = 0.0,
        anchor_peak_strong_bonus: float = 0.35,
        anchor_peak_strong_min_len: int = 2,
        num_experts: int = 5,

        # Language backbone
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 32,
        lora_target_modules: Optional[list] = None,
        llm_path: Optional[str] = None,
        llm_backbone_type: str = 'auto',

        # Runtime options
        dropout: float = 0.1,
        device: str = 'cuda',
        max_seq_len: Optional[int] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.d_model = d_model
        self.device = device
        self.output_size = hidden_dim  # Retained for compatibility with the original API.
        self.max_seq_len = max_seq_len
        self.llm_path = llm_path or 'params/gpt2'
        self.llm_backbone_type = str(llm_backbone_type or 'auto').lower()
        self.llm_is_gpt2 = False
        self.llm_model_type = 'gpt2'

        self.use_dynamic_tokenization = use_dynamic_tokenization
        self.dt_feature_mode = dt_feature_mode
        self.dt_encoder_variant = dt_encoder_variant
        self.use_masked_dt_stats = use_masked_dt_stats
        self.use_dt_geometric_features = use_dt_geometric_features
        self.use_dt_minmax = use_dt_minmax
        self.use_segment_adapter = use_segment_adapter
        self.reprogrammer_type = reprogrammer_type
        self.use_stat_features = use_stat_features
        self.motion_use_relative_features = motion_use_relative_features
        self.motion_use_max_pool = motion_use_max_pool
        self.segment_adapter_mode = segment_adapter_mode
        self.use_contextual_prompts = use_contextual_prompts
        self.retrieval_prompt_task = retrieval_prompt_task
        self.use_cross_readout = use_cross_readout
        self.use_llm_query_tokens = use_llm_query_tokens
        self.num_llm_query_tokens = num_llm_query_tokens
        self.use_point_context_tokens = use_point_context_tokens
        self.point_context_k = point_context_k
        self.use_point_detail_tokens = use_point_detail_tokens
        self.point_detail_stride = max(1, int(point_detail_stride))
        self.point_detail_tail_k = max(0, int(point_detail_tail_k))
        self.use_dual_path_point_backbone = use_dual_path_point_backbone
        self.dual_path_point_stride = max(1, int(dual_path_point_stride))
        self.drop_tokenized_segment_path = drop_tokenized_segment_path
        self.motion_use_attention_pool = motion_use_attention_pool
        self.use_virtual_anchors = use_virtual_anchors
        self.num_virtual_anchors = num_virtual_anchors
        self.use_task_specific_predictor = use_task_specific_predictor
        self.task_predictor_style = task_predictor_style
        self.use_macro_context_prompt = use_macro_context_prompt
        self.macro_context_dim = macro_context_dim
        self.macro_prompt_len = macro_prompt_len
        self.use_tte_dual_branch = use_tte_dual_branch
        self.use_tte_residual = use_tte_residual
        self.use_tail_readout = use_tail_readout
        self.tail_readout_k = int(tail_readout_k)
        self.tail_readout_scale = float(tail_readout_scale)
        self.use_segment_residual_readout = use_segment_residual_readout
        self.segment_residual_scale = float(segment_residual_scale)
        self.segment_residual_init_bias = float(segment_residual_init_bias)
        self.use_semantic_residual_decoder = use_semantic_residual_decoder
        self.semantic_residual_scale = float(semantic_residual_scale)
        self.semantic_residual_init_bias = float(semantic_residual_init_bias)
        self.use_endpoint_dp_prior = bool(use_endpoint_dp_prior)
        self.endpoint_prior_tail_k = max(1, int(endpoint_prior_tail_k))
        self.endpoint_prior_steps = float(endpoint_prior_steps)
        self.endpoint_prior_residual_scale = float(endpoint_prior_residual_scale)
        self.endpoint_prior_gate_bias = float(endpoint_prior_gate_bias)
        self.use_bigcity_tte_style = use_bigcity_tte_style
        self.tte_semantic_num_buckets = tte_semantic_num_buckets
        self.bigcity_tte_prompt_text = bigcity_tte_prompt_text
        self.use_bigcity_dp_style = use_bigcity_dp_style
        self.bigcity_dp_prompt_text = bigcity_dp_prompt_text
        self.use_llm_backbone = use_llm_backbone
        self.use_llm_bypass_fusion = use_llm_bypass_fusion
        self.llm_bypass_init_gate = float(llm_bypass_init_gate)
        self.use_llm_residual_verifier = use_llm_residual_verifier
        self.llm_residual_scale = float(llm_residual_scale)
        self.llm_residual_init_bias = float(llm_residual_init_bias)
        self.use_motion_event_semantics = use_motion_event_semantics
        self.num_motion_events = int(num_motion_events)
        self.motion_event_temperature = float(motion_event_temperature)
        self.motion_event_residual = float(motion_event_residual)
        self.use_motion_event_llm_readout = use_motion_event_llm_readout
        self.motion_event_readout_scale = float(motion_event_readout_scale)
        self.motion_event_readout_init_bias = float(motion_event_readout_init_bias)
        self.use_llm_semantic_teacher = use_llm_semantic_teacher
        self.use_motion_event_token_fusion = use_motion_event_token_fusion
        self.use_motion_event_llm_fusion = use_motion_event_llm_fusion
        self.use_semantic_event_tokens = use_semantic_event_tokens
        self.semantic_event_token_scale = float(semantic_event_token_scale)
        self.use_semantic_llm_grounding = use_semantic_llm_grounding
        self.use_llm_boundary_feedback = use_llm_boundary_feedback
        self.llm_boundary_feedback_scale = float(llm_boundary_feedback_scale)
        self.use_road_structure_encoder = use_road_structure_encoder
        self.road_structure_mode = road_structure_mode
        self.road_structure_feature_mode = road_structure_feature_mode
        self.road_gate_scale = float(road_gate_scale)
        self.road_gate_tail_k = int(road_gate_tail_k)
        self.use_multiscale_fusion = use_multiscale_fusion
        self.multiscale_fusion_scale = float(multiscale_fusion_scale)
        self.road_structure_dim = 14 if road_structure_feature_mode == 'spatiotemporal' else 6
        self.num_semantic_anchors = num_semantic_anchors
        self.semantic_anchor_temperature = semantic_anchor_temperature
        self.semantic_anchor_residual = semantic_anchor_residual
        self.road_vocab_size = road_vocab_size
        self.time_reg_dim = time_reg_dim
        if tokenization_mode is None:
            tokenization_mode = 'dynamic' if use_dynamic_tokenization else 'none'
        self.tokenization_mode = tokenization_mode

        if token_lengths is None:
            token_lengths = [2, 4, 8, 16, 32]
        if min_segment_len is None:
            min_segment_len = max(1, min(token_lengths))
        if max_segment_len is None:
            max_segment_len = max(token_lengths)
        self.min_segment_len = min_segment_len
        self.max_segment_len = max_segment_len

        # [1] Motion-state tokenization
        if self.tokenization_mode in {'dynamic', 'dynamic_v2', 'dynamic_v3', 'dynamic_v4', 'dynamic_learned', 'dynamic_llm_guided', 'dynamic_llm_peak', 'dynamic_anchor_peak', 'dynamic_budget_peak', 'dynamic_event_coherent', 'dynamic_semantic_event', 'dynamic_event_purity', 'dynamic_event_anchor_purity', 'dynamic_semantic_overlap', 'dynamic_multiscale_changepoint', 'dynamic_hierarchical_changepoint', 'fixed', 'semantic'}:
            self.tokenizer = DynamicTokenizer(
                mode=self.tokenization_mode,
                token_lengths=token_lengths,
                min_segment_len=min_segment_len,
                max_segment_len=max_segment_len,
                fixed_token_length=fixed_token_length,
                device=device,
                use_change_score=use_change_score,
                use_length_smoothing=use_length_smoothing,
                tail_fine_k=tail_fine_k,
                tail_fine_length=tail_fine_length,
                anchor_peak_compression_weight=anchor_peak_compression_weight,
                anchor_peak_length_penalty=anchor_peak_length_penalty,
                anchor_peak_short_bias=anchor_peak_short_bias,
                anchor_peak_strong_bonus=anchor_peak_strong_bonus,
                anchor_peak_strong_min_len=anchor_peak_strong_min_len,
            )
        else:
            self.tokenizer = None

        # [2] Primitive encoding
        stat_dims_per_feat = 2
        if self.dt_feature_mode == 'enhanced' and self.use_dt_minmax:
            stat_dims_per_feat += 2
        geometric_dims = 4 if self.dt_feature_mode == 'enhanced' and self.use_dt_geometric_features else 0
        self.token_feature_dim = 3 * stat_dims_per_feat + geometric_dims

        semantic_hidden_dim = hidden_dim // 2
        self.semantic_hidden_dim = semantic_hidden_dim
        self.motion_encoder_input_dim = 8
        if self.dt_encoder_variant in {'motion_v2', 'motion_v3'}:
            self.motion_point_encoder = nn.Sequential(
                nn.Linear(self.motion_encoder_input_dim, semantic_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(semantic_hidden_dim, semantic_hidden_dim),
                nn.ReLU(),
            )
            if self.dt_encoder_variant == 'motion_v3':
                self.motion_temporal_encoder = nn.Sequential(
                    nn.Conv1d(semantic_hidden_dim, semantic_hidden_dim, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(semantic_hidden_dim, semantic_hidden_dim, kernel_size=3, padding=1),
                    nn.ReLU(),
                )
                token_encoder_input_dim = self.token_feature_dim + semantic_hidden_dim * 3
            else:
                self.motion_temporal_encoder = None
                token_encoder_input_dim = self.token_feature_dim + semantic_hidden_dim * (2 if motion_use_max_pool else 1)
                if motion_use_attention_pool:
                    token_encoder_input_dim += semantic_hidden_dim
        else:
            self.motion_point_encoder = None
            self.motion_temporal_encoder = None
            token_encoder_input_dim = self.token_feature_dim

        if self.use_road_structure_encoder and self.road_structure_mode in {'concat', 'both'}:
            token_encoder_input_dim += self.road_structure_dim

        self.token_encoder = nn.Sequential(
            nn.Linear(token_encoder_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
        )

        if motion_use_attention_pool and self.dt_encoder_variant in {'motion_v2', 'motion_v3'}:
            self.motion_attention_scorer = nn.Linear(semantic_hidden_dim, 1)
        else:
            self.motion_attention_scorer = None

        if self.use_road_structure_encoder:
            self.road_structure_encoder = nn.Sequential(
                nn.Linear(self.road_structure_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.road_structure_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.road_context_norm = nn.LayerNorm(hidden_dim)
        else:
            self.road_structure_encoder = None
            self.road_structure_gate = None
            self.road_context_norm = None

        if self.use_multiscale_fusion:
            ms_heads = max(1, min(int(multiscale_fusion_heads), max(1, hidden_dim // 16)))
            while hidden_dim % ms_heads != 0 and ms_heads > 1:
                ms_heads -= 1
            self.ms_local_conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=1)
            self.ms_local_conv5 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=1)
            self.ms_global_attn = nn.MultiheadAttention(hidden_dim, num_heads=ms_heads, dropout=dropout, batch_first=True)
            self.ms_fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.ms_fusion_residual_gate = nn.Parameter(torch.tensor(-2.5))
            self.ms_fusion_norm = nn.LayerNorm(hidden_dim)
        else:
            self.ms_local_conv3 = None
            self.ms_local_conv5 = None
            self.ms_global_attn = None
            self.ms_fusion_gate = None
            self.ms_fusion_residual_gate = None
            self.ms_fusion_norm = None

        if use_point_context_tokens or use_point_detail_tokens or use_dual_path_point_backbone:
            self.point_context_encoder = nn.Sequential(
                nn.Linear(12, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.point_context_norm = nn.LayerNorm(hidden_dim)
        else:
            self.point_context_encoder = None
            self.point_context_norm = None

        if use_segment_residual_readout:
            self.segment_residual_context = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.segment_residual_gate = nn.Linear(d_model * 2, 1)
            self.segment_residual_head = nn.Linear(d_model, 2)
            nn.init.constant_(self.segment_residual_gate.bias, self.segment_residual_init_bias)
            nn.init.zeros_(self.segment_residual_head.weight)
            nn.init.zeros_(self.segment_residual_head.bias)
        else:
            self.segment_residual_context = None
            self.segment_residual_gate = None
            self.segment_residual_head = None

        if use_semantic_residual_decoder:
            self.semantic_point_context = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.semantic_point_head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 2),
            )
            self.semantic_segment_context = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.semantic_residual_gate = nn.Linear(d_model * 3, 1)
            self.semantic_residual_head = nn.Linear(d_model * 2, 2)
            nn.init.constant_(self.semantic_residual_gate.bias, self.semantic_residual_init_bias)
            nn.init.zeros_(self.semantic_residual_head.weight)
            nn.init.zeros_(self.semantic_residual_head.bias)
        else:
            self.semantic_point_context = None
            self.semantic_point_head = None
            self.semantic_segment_context = None
            self.semantic_residual_gate = None
            self.semantic_residual_head = None

        if use_endpoint_dp_prior:
            self.endpoint_prior_gate = nn.Sequential(
                nn.LayerNorm(d_model + 10),
                nn.Linear(d_model + 10, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
            nn.init.constant_(self.endpoint_prior_gate[-1].bias, self.endpoint_prior_gate_bias)
        else:
            self.endpoint_prior_gate = None


        if self.tokenization_mode in {'dynamic_llm_guided', 'dynamic_llm_peak', 'dynamic_anchor_peak', 'dynamic_budget_peak', 'dynamic_event_coherent', 'dynamic_semantic_event', 'dynamic_event_purity', 'dynamic_event_anchor_purity', 'dynamic_semantic_overlap', 'dynamic_multiscale_changepoint', 'dynamic_hierarchical_changepoint'}:
            self.boundary_point_encoder = nn.Sequential(
                nn.Linear(12, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Tanh(),
            )
            self.boundary_context_projector = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 4),
                nn.Tanh(),
            )
            self.boundary_pair_context_projector = nn.Sequential(
                nn.Linear(d_model * 3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 4),
                nn.Tanh(),
            )
        else:
            self.boundary_point_encoder = None
            self.boundary_context_projector = None
            self.boundary_pair_context_projector = None
        self.register_buffer('llm_boundary_prototypes', torch.empty(0), persistent=False)

        if use_llm_bypass_fusion:
            self.llm_bypass_gate_logit = nn.Parameter(torch.tensor(float(llm_bypass_init_gate)))
            self.llm_bypass_traj_norm = nn.LayerNorm(d_model)
            self.llm_bypass_placeholder_norm = nn.LayerNorm(d_model)
        else:
            self.llm_bypass_gate_logit = None
            self.llm_bypass_traj_norm = None
            self.llm_bypass_placeholder_norm = None

        if use_llm_residual_verifier:
            self.llm_residual_context = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.llm_residual_gate = nn.Linear(d_model, 1)
            self.llm_residual_head = nn.Linear(d_model, 2)
            nn.init.constant_(self.llm_residual_gate.bias, self.llm_residual_init_bias)
            nn.init.zeros_(self.llm_residual_head.weight)
            nn.init.zeros_(self.llm_residual_head.bias)
        else:
            self.llm_residual_context = None
            self.llm_residual_gate = None
            self.llm_residual_head = None

        if use_motion_event_semantics or use_llm_semantic_teacher:
            self.motion_event_classifier = nn.Sequential(
                nn.LayerNorm(9),
                nn.Linear(9, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_motion_events),
            )
            self.motion_event_hidden_embeds = nn.Parameter(torch.randn(num_motion_events, hidden_dim) * 0.02)
            self.motion_event_token_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.motion_event_token_norm = nn.LayerNorm(hidden_dim)
            self.motion_event_llm_embeds = nn.Parameter(torch.randn(num_motion_events, d_model) * 0.02)
            self.motion_event_llm_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid(),
            )
            self.motion_event_llm_norm = nn.LayerNorm(d_model)
            if use_semantic_event_tokens:
                self.semantic_event_token_gate = nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.Sigmoid(),
                )
                self.semantic_event_token_norm = nn.LayerNorm(d_model)
            else:
                self.semantic_event_token_gate = None
                self.semantic_event_token_norm = None
            if use_motion_event_llm_readout:
                self.motion_event_readout_context = nn.Sequential(
                    nn.LayerNorm(d_model * 3),
                    nn.Linear(d_model * 3, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                )
                self.motion_event_readout_gate = nn.Linear(d_model, 1)
                self.motion_event_readout_head = nn.Linear(d_model, 2)
                nn.init.constant_(self.motion_event_readout_gate.bias, self.motion_event_readout_init_bias)
                nn.init.zeros_(self.motion_event_readout_head.weight)
                nn.init.zeros_(self.motion_event_readout_head.bias)
            else:
                self.motion_event_readout_context = None
                self.motion_event_readout_gate = None
                self.motion_event_readout_head = None
        else:
            self.motion_event_classifier = None
            self.motion_event_hidden_embeds = None
            self.motion_event_token_gate = None
            self.motion_event_token_norm = None
            self.motion_event_llm_embeds = None
            self.motion_event_llm_gate = None
            self.motion_event_llm_norm = None
            self.semantic_event_token_gate = None
            self.semantic_event_token_norm = None
            self.motion_event_readout_context = None
            self.motion_event_readout_gate = None
            self.motion_event_readout_head = None

        if use_virtual_anchors:
            self.virtual_anchors = nn.Parameter(torch.randn(num_virtual_anchors, hidden_dim) * 0.02)
            self.virtual_anchor_context = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
            self.virtual_anchor_gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.virtual_anchor_norm = nn.LayerNorm(hidden_dim)
        else:
            self.virtual_anchors = None
            self.virtual_anchor_context = None
            self.virtual_anchor_gate = None
            self.virtual_anchor_norm = None

        # Keep shared trajectory-to-language modules comparable across ablations.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202601)
            self.primitive_language_bridge = PrimitiveLanguageBridge(
                input_dim=hidden_dim,
                d_model=d_model,
                dropout=dropout,
                reprogrammer_mode=reprogrammer_type,
                adapter_mode=segment_adapter_mode,
                use_adapter=use_segment_adapter,
                adapter_layers=segment_adapter_layers,
                adapter_heads=segment_adapter_heads,
                num_heads=max(1, min(4, num_heads)),
            )

        # [6] Task prompts and GPT-2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202602)
            self.task_prompt_encoder = TaskPromptEncoder(
                d_model=d_model,
                use_contextual_prompts=use_contextual_prompts,
                retrieval_prompt_task=retrieval_prompt_task,
                use_macro_context_prompt=use_macro_context_prompt,
                macro_context_dim=macro_context_dim,
                macro_prompt_len=macro_prompt_len,
            )
        if use_bigcity_tte_style or use_bigcity_dp_style:
            self.bigcity_special_token = nn.Embedding(2, d_model)
        else:
            self.bigcity_special_token = None

        if use_cross_readout:
            self.readout_queries = nn.ParameterDict({
                'tte': nn.Parameter(torch.randn(1, d_model)),
                'interpolation': nn.Parameter(torch.randn(1, d_model)),
                'search': nn.Parameter(torch.randn(1, d_model)),
                'dp': nn.Parameter(torch.randn(1, d_model)),
            })
            readout_heads = max(1, min(cross_readout_heads, num_heads))
            self.cross_readout = nn.MultiheadAttention(
                d_model,
                num_heads=readout_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.cross_readout_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
            self.cross_readout_context = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Tanh(),
            )
            self.cross_readout_norm = nn.LayerNorm(d_model)
        else:
            self.readout_queries = None
            self.cross_readout = None
            self.cross_readout_gate = None
            self.cross_readout_context = None
            self.cross_readout_norm = None

        if use_llm_query_tokens:
            self.llm_semantic_queries = nn.ParameterDict({
                'tte': nn.Parameter(torch.randn(num_llm_query_tokens, d_model) * 0.02),
                'interpolation': nn.Parameter(torch.randn(num_llm_query_tokens, d_model) * 0.02),
                'search': nn.Parameter(torch.randn(num_llm_query_tokens, d_model) * 0.02),
                'dp': nn.Parameter(torch.randn(num_llm_query_tokens, d_model) * 0.02),
            })
            self.llm_query_context = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Tanh(),
            )
            self.llm_query_gate = nn.Sequential(
                nn.Linear(d_model, num_llm_query_tokens),
                nn.Sigmoid(),
            )
            self.llm_query_output_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid(),
            )
            self.llm_query_norm = nn.LayerNorm(d_model)
        else:
            self.llm_semantic_queries = None
            self.llm_query_context = None
            self.llm_query_gate = None
            self.llm_query_output_gate = None
            self.llm_query_norm = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202603)
            self.lightweight_search_head = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        if use_semantic_llm_grounding:
            self.semantic_anchor_classifier = nn.Linear(hidden_dim, num_semantic_anchors)
            self.semantic_anchor_embeds = nn.Parameter(torch.randn(num_semantic_anchors, d_model) * 0.02)
            self.semantic_token_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid(),
            )
            self.semantic_output_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid(),
            )
            self.semantic_grounding_norm = nn.LayerNorm(d_model)
        else:
            self.semantic_anchor_classifier = None
            self.semantic_anchor_embeds = None
            self.semantic_token_gate = None
            self.semantic_output_gate = None
            self.semantic_grounding_norm = None

        self.gpt2 = GPT2Model.from_pretrained(self.llm_path, local_files_only=True)
        if self.gpt2.config.n_embd != d_model:
            raise ValueError("Expected a GPT-2 backbone with embedding width 768.")
        self.llm_model_type = "gpt2"
        self.llm_is_gpt2 = True
        self.use_pretrained_gpt2 = True

        # LoRA
        if use_lora:
            if self.llm_is_gpt2:
                default_target_modules = ["c_attn", "c_proj"]
            elif self.llm_model_type == 'random_transformer':
                default_target_modules = ["query", "key", "value"]
            else:
                default_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
            target_modules = lora_target_modules or default_target_modules
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                fan_in_fan_out=self.llm_is_gpt2,
            )
            self.gpt2 = get_peft_model(self.gpt2, lora_config)
        self.use_lora = use_lora

        gpt2_model_for_limit = self.gpt2.base_model.model if self.use_lora else self.gpt2
        llm_max_positions = getattr(gpt2_model_for_limit.config, 'n_positions', None) or getattr(gpt2_model_for_limit.config, 'max_position_embeddings', None)
        if self.max_seq_len is None:
            self.max_seq_len = llm_max_positions

        # [8] Unified decoder
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202604)
            self.decoder = UnifiedDecoder(
                d_model=d_model,
                hidden_dim=256,
                dropout=dropout,
                use_task_specific_predictor=use_task_specific_predictor,
                predictor_style=task_predictor_style,
                use_bigcity_tte_head=use_bigcity_tte_style,
                use_bigcity_dp_head=use_bigcity_dp_style,
                use_tte_dual_branch=use_tte_dual_branch,
                use_tte_residual=use_tte_residual,
                use_tail_readout=use_tail_readout,
                tail_readout_k=tail_readout_k,
                tail_readout_scale=tail_readout_scale,
                tte_macro_context_dim=macro_context_dim,
                road_vocab_size=road_vocab_size,
                time_reg_dim=time_reg_dim,
                tte_semantic_num_buckets=tte_semantic_num_buckets,
            )
        self._init_bigcity_prompts()
        self._init_semantic_anchor_prompts()
        self._init_motion_event_prompts()
        self._init_llm_query_prompts()
        self._init_llm_boundary_prototypes()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _build_segment_residual_summary(
        self,
        segment_hidden: Optional[torch.Tensor],
        segment_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if (
            not self.use_segment_residual_readout
            or self.segment_residual_context is None
            or segment_hidden is None
            or segment_hidden.numel() == 0
            or self.tokenization_mode in {'fixed', 'none'}
        ):
            return None
        if segment_mask is None:
            segment_mask = torch.ones(
                segment_hidden.shape[:2],
                device=segment_hidden.device,
                dtype=torch.bool,
            )
        mask = segment_mask.to(segment_hidden.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        seg_mean = (segment_hidden * mask).sum(dim=1) / denom
        masked_hidden = segment_hidden.masked_fill(segment_mask.unsqueeze(-1) == 0, float('-inf'))
        seg_max = masked_hidden.max(dim=1).values
        seg_max = torch.where(torch.isfinite(seg_max), seg_max, torch.zeros_like(seg_max))

        tail_context = []
        tail_k = max(1, min(self.tail_readout_k, segment_hidden.shape[1]))
        for i in range(segment_hidden.shape[0]):
            valid_hidden = segment_hidden[i][segment_mask[i]]
            if valid_hidden.numel() == 0:
                tail_context.append(torch.zeros(segment_hidden.shape[-1], device=segment_hidden.device, dtype=segment_hidden.dtype))
            else:
                tail_context.append(valid_hidden[-tail_k:].mean(dim=0))
        seg_tail = torch.stack(tail_context, dim=0)
        return self.segment_residual_context(torch.cat([seg_mean, seg_max, seg_tail], dim=-1))

    def _apply_segment_residual_readout(
        self,
        output: torch.Tensor,
        reference_hidden: torch.Tensor,
        segment_summary: Optional[torch.Tensor],
        task: str,
    ) -> torch.Tensor:
        if (
            segment_summary is None
            or self.segment_residual_gate is None
            or self.segment_residual_head is None
            or task not in {'dp', 'interpolation'}
            or output.shape[-1] != 2
        ):
            return output
        reference_hidden = reference_hidden.to(segment_summary.dtype)
        gate = torch.sigmoid(self.segment_residual_gate(torch.cat([reference_hidden, segment_summary], dim=-1)))
        delta = torch.tanh(self.segment_residual_head(segment_summary)) * self.segment_residual_scale
        return output + gate.to(output.dtype) * delta.to(output.dtype)

    def _semantic_summary(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = mask.to(dtype=hidden.dtype, device=hidden.device)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_hidden = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
        max_hidden = hidden.masked_fill(mask.unsqueeze(-1) == 0, float('-inf')).max(dim=1).values
        max_hidden = torch.where(torch.isfinite(max_hidden), max_hidden, torch.zeros_like(max_hidden))

        tail_hidden = []
        tail_k = max(1, min(self.tail_readout_k, hidden.shape[1]))
        bool_mask = mask > 0
        for i in range(hidden.shape[0]):
            valid_hidden = hidden[i][bool_mask[i]]
            if valid_hidden.numel() == 0:
                tail_hidden.append(torch.zeros(hidden.shape[-1], device=hidden.device, dtype=hidden.dtype))
            else:
                tail_hidden.append(valid_hidden[-tail_k:].mean(dim=0))
        tail_hidden = torch.stack(tail_hidden, dim=0)
        return torch.cat([mean_hidden, max_hidden, tail_hidden], dim=-1)

    def _apply_semantic_residual_decoder(
        self,
        fallback_output: torch.Tensor,
        hidden_states: torch.Tensor,
        traj_start: int,
        traj_end: int,
        traj_token_mask: Optional[torch.Tensor],
        segment_start: int,
        segment_token_count: int,
        reference_hidden: torch.Tensor,
        task: str,
    ) -> torch.Tensor:
        if (
            not self.use_semantic_residual_decoder
            or self.semantic_point_context is None
            or self.semantic_point_head is None
            or self.semantic_segment_context is None
            or self.semantic_residual_gate is None
            or self.semantic_residual_head is None
            or task not in {'dp', 'interpolation'}
            or fallback_output.shape[-1] != 2
            or traj_end <= traj_start
        ):
            return fallback_output

        traj_hidden = hidden_states[:, traj_start:traj_end, :]
        if traj_hidden.numel() == 0:
            return fallback_output
        if traj_token_mask is None:
            traj_token_mask = torch.ones(traj_hidden.shape[:2], device=traj_hidden.device, dtype=torch.bool)
        else:
            traj_token_mask = traj_token_mask[:, :traj_hidden.shape[1]].to(device=traj_hidden.device, dtype=torch.bool)

        point_split_count = (
            max(0, min(int(segment_start) + int(segment_token_count), traj_hidden.shape[1]))
            if self.use_point_detail_tokens
            else 0
        )
        semantic_segment_start = max(0, min(int(segment_start), traj_hidden.shape[1]))
        semantic_segment_end = max(
            semantic_segment_start,
            min(semantic_segment_start + int(segment_token_count), traj_hidden.shape[1]),
        )
        semantic_segment_count = (
            0
            if self.tokenization_mode in {'fixed', 'none'}
            else semantic_segment_end - semantic_segment_start
        )

        point_hidden = traj_hidden[:, point_split_count:, :]
        point_mask = traj_token_mask[:, point_split_count:]
        if point_hidden.shape[1] == 0:
            point_hidden = traj_hidden
            point_mask = traj_token_mask

        point_context = self.semantic_point_context(self._semantic_summary(point_hidden, point_mask))
        reference_hidden = reference_hidden.to(point_context.dtype)
        base_output = self.semantic_point_head(torch.cat([reference_hidden, point_context], dim=-1))

        if semantic_segment_count <= 0:
            return base_output.to(fallback_output.dtype)

        segment_hidden = traj_hidden[:, semantic_segment_start:semantic_segment_end, :]
        segment_mask = traj_token_mask[:, semantic_segment_start:semantic_segment_end]
        segment_context = self.semantic_segment_context(self._semantic_summary(segment_hidden, segment_mask))
        gate_input = torch.cat([reference_hidden, point_context, segment_context], dim=-1)
        residual_input = torch.cat([point_context, segment_context], dim=-1)
        gate = torch.sigmoid(self.semantic_residual_gate(gate_input))
        delta = torch.tanh(self.semantic_residual_head(residual_input)) * self.semantic_residual_scale
        return (base_output + gate * delta).to(fallback_output.dtype)

    def _build_endpoint_dp_prior(
        self,
        trajectory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a padding-aware local-motion prior for DP.

        DP labels are the future displacement from the last observed point.
        Instead of asking the LLM head to regress that displacement from zero,
        use the recent observed motion as a geometric anchor and let the model
        predict a semantic residual around it.
        """
        batch_size, seq_len, feature_dim = trajectory.shape
        device = trajectory.device
        dtype = trajectory.dtype
        zero_prior = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        zero_features = torch.zeros(batch_size, 10, device=device, dtype=dtype)
        if seq_len <= 1 or feature_dim <= 4:
            return zero_prior, zero_features

        point_valid = trajectory.abs().sum(dim=-1) > 0
        valid_lengths = point_valid.long().sum(dim=1).clamp(min=2)
        first_idx = torch.zeros(batch_size, device=device, dtype=torch.long)
        last_idx = (valid_lengths - 1).clamp(min=1, max=seq_len - 1)

        batch_idx = torch.arange(batch_size, device=device)
        first_obs = trajectory[batch_idx, first_idx]
        last_obs = trajectory[batch_idx, last_idx]

        step_dx = (trajectory[:, 1:, 3] - trajectory[:, :-1, 3]) * 96000.0
        step_dy = (trajectory[:, 1:, 4] - trajectory[:, :-1, 4]) * 111000.0
        step_valid = point_valid[:, 1:] & point_valid[:, :-1]

        mean_steps = []
        last_steps = []
        for b in range(batch_size):
            end = int((valid_lengths[b] - 1).item())
            start = max(0, end - self.endpoint_prior_tail_k)
            valid = step_valid[b, start:end]
            if valid.any():
                dx = step_dx[b, start:end][valid]
                dy = step_dy[b, start:end][valid]
                mean_step = torch.stack([dx.mean(), dy.mean()])
                last_step = torch.stack([dx[-1], dy[-1]])
            else:
                mean_step = zero_prior[b]
                last_step = zero_prior[b]
            mean_steps.append(mean_step)
            last_steps.append(last_step)
        mean_step = torch.stack(mean_steps, dim=0).to(device=device, dtype=dtype)
        last_step = torch.stack(last_steps, dim=0).to(device=device, dtype=dtype)

        prior = mean_step * self.endpoint_prior_steps
        obs_disp = torch.stack([
            (last_obs[:, 3] - first_obs[:, 3]) * 96000.0,
            (last_obs[:, 4] - first_obs[:, 4]) * 111000.0,
        ], dim=-1)

        last_speed = last_obs[:, 8].clamp(min=0.0) if feature_dim > 8 else torch.zeros(batch_size, device=device, dtype=dtype)
        mean_speed = torch.zeros(batch_size, device=device, dtype=dtype)
        if feature_dim > 8:
            speed_values = trajectory[:, :, 8].clamp(min=0.0)
            speed_mask = point_valid.to(dtype)
            mean_speed = (speed_values * speed_mask).sum(dim=1) / speed_mask.sum(dim=1).clamp(min=1.0)
        heading = last_obs[:, 10] if feature_dim > 10 else torch.zeros(batch_size, device=device, dtype=dtype)
        heading_rad = heading * (torch.pi / 180.0)

        features = torch.cat([
            prior / 500.0,
            mean_step / 100.0,
            last_step / 100.0,
            obs_disp / 1000.0,
            (last_speed / 30.0).unsqueeze(-1),
            torch.stack([torch.sin(heading_rad), torch.cos(heading_rad)], dim=-1),
        ], dim=-1)
        if features.shape[-1] != 10:
            features = zero_features
        return prior, features.to(dtype)

    def _apply_endpoint_dp_prior(
        self,
        output: torch.Tensor,
        trajectory: torch.Tensor,
        reference_hidden: Optional[torch.Tensor],
        task: str,
    ) -> torch.Tensor:
        if (
            not self.use_endpoint_dp_prior
            or task != 'dp'
            or output.shape[-1] != 2
        ):
            return output
        prior, prior_features = self._build_endpoint_dp_prior(trajectory)
        if reference_hidden is None or self.endpoint_prior_gate is None:
            return (prior + self.endpoint_prior_residual_scale * output).to(output.dtype)
        reference_hidden = reference_hidden.to(prior_features.dtype)
        gate_input = torch.cat([reference_hidden, prior_features], dim=-1)
        residual_gate = torch.sigmoid(self.endpoint_prior_gate(gate_input)).to(output.dtype)
        return (prior.to(output.dtype) + residual_gate * self.endpoint_prior_residual_scale * output).to(output.dtype)

    def _init_bigcity_prompts(self):
        self.bigcity_prompt_tokenizer = None
        self.register_buffer('bigcity_tte_prompt_ids', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('bigcity_dp_prompt_ids', torch.empty(0, dtype=torch.long), persistent=False)
        if (not self.use_bigcity_tte_style and not self.use_bigcity_dp_style) or not self.llm_is_gpt2:
            return
        prompt_source = self.llm_path if os.path.exists(self.llm_path) else None
        if prompt_source is None:
            return
        try:
            self.bigcity_prompt_tokenizer = GPT2Tokenizer.from_pretrained(prompt_source, local_files_only=True)
            if self.use_bigcity_tte_style:
                tte_prompt_ids = self.bigcity_prompt_tokenizer.encode(self.bigcity_tte_prompt_text, add_special_tokens=False)
                self.bigcity_tte_prompt_ids = torch.tensor(tte_prompt_ids, dtype=torch.long)
            if self.use_bigcity_dp_style:
                dp_prompt_ids = self.bigcity_prompt_tokenizer.encode(self.bigcity_dp_prompt_text, add_special_tokens=False)
                self.bigcity_dp_prompt_ids = torch.tensor(dp_prompt_ids, dtype=torch.long)
        except Exception as e:
            print(f"Failed to initialize BIGCity-style prompts: {e}")
            self.use_bigcity_tte_style = False
            self.use_bigcity_dp_style = False

    def _init_semantic_anchor_prompts(self):
        if not self.use_semantic_llm_grounding or self.semantic_anchor_embeds is None or not self.llm_is_gpt2:
            return
        prompt_source = self.llm_path if os.path.exists(self.llm_path) else None
        if prompt_source is None:
            return
        anchor_texts = [
            'straight stable movement',
            'frequent turning movement',
            'slow congested movement',
            'fast corridor movement',
            'stop and go behavior',
            'accelerating movement',
            'decelerating movement',
            'long distance travel',
            'short local movement',
            'detour like movement',
            'destination approaching movement',
            'wandering local trajectory',
        ][: self.num_semantic_anchors]
        try:
            tokenizer = GPT2Tokenizer.from_pretrained(prompt_source, local_files_only=True)
            llm_model = self._get_llm_model()
            embedding = self._get_input_embeddings_module(llm_model)
            vectors = []
            with torch.no_grad():
                for text in anchor_texts:
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if not ids:
                        continue
                    token_ids = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
                    vectors.append(embedding(token_ids).mean(dim=0).detach().float().cpu())
            if vectors:
                init = torch.stack(vectors, dim=0)
                rows = min(init.shape[0], self.semantic_anchor_embeds.shape[0])
                self.semantic_anchor_embeds.data[:rows].copy_(init[:rows].to(self.semantic_anchor_embeds.device, self.semantic_anchor_embeds.dtype))
                print(f'Initialized semantic anchors: {rows}/{self.semantic_anchor_embeds.shape[0]}')
        except Exception as e:
            print(f'Failed to initialize semantic anchors: {e}')

    def _get_llm_model(self):
        return self.gpt2.base_model.model if self.use_lora else self.gpt2

    @staticmethod
    def _get_input_embeddings_module(llm_model):
        if hasattr(llm_model, 'wte'):
            return llm_model.wte
        if hasattr(llm_model, 'get_input_embeddings'):
            return llm_model.get_input_embeddings()
        raise AttributeError('LLM model does not expose input embeddings')

    def _init_motion_event_prompts(self):
        if not self.use_motion_event_semantics or self.motion_event_llm_embeds is None or not self.llm_is_gpt2:
            return
        prompt_source = self.llm_path if os.path.exists(self.llm_path) else None
        if prompt_source is None:
            return
        event_texts = [
            'stable straight trajectory segment',
            'sharp turning trajectory segment',
            'slow congested stop and go segment',
            'fast corridor movement segment',
            'accelerating movement segment',
            'decelerating movement segment',
            'road switching transition segment',
            'destination approaching local segment',
        ][: self.num_motion_events]
        try:
            tokenizer = GPT2Tokenizer.from_pretrained(prompt_source, local_files_only=True)
            llm_model = self._get_llm_model()
            embedding = self._get_input_embeddings_module(llm_model)
            vectors = []
            with torch.no_grad():
                for text in event_texts:
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if not ids:
                        continue
                    token_ids = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
                    vectors.append(embedding(token_ids).mean(dim=0).detach().float().cpu())
            if vectors:
                init = torch.stack(vectors, dim=0)
                rows = min(init.shape[0], self.motion_event_llm_embeds.shape[0])
                self.motion_event_llm_embeds.data[:rows].copy_(init[:rows].to(self.motion_event_llm_embeds.device, self.motion_event_llm_embeds.dtype))
                print(f'Initialized motion event semantic anchors: {rows}/{self.motion_event_llm_embeds.shape[0]}')
        except Exception as e:
            print(f'Failed to initialize motion event semantic anchors: {e}')

    def _init_llm_query_prompts(self):
        if not self.use_llm_query_tokens or self.llm_semantic_queries is None or not self.llm_is_gpt2:
            return
        prompt_source = self.llm_path if os.path.exists(self.llm_path) else None
        if prompt_source is None:
            return
        query_texts = {
            'dp': [
                'predict destination displacement',
                'infer final location from movement intent',
                'reason about destination approaching pattern',
                'estimate where the trajectory will end',
            ],
            'tte': [
                'estimate travel time',
                'reason about speed duration and arrival time',
                'predict remaining trip time',
                'infer temporal mobility pattern',
            ],
            'interpolation': [
                'recover missing trajectory geometry',
                'infer spatial temporal path continuity',
                'reason about missing movement segment',
                'reconstruct trajectory points',
            ],
            'search': [
                'match similar trajectory semantics',
                'retrieve mobility pattern',
                'compare movement behavior',
                'rank trajectory similarity',
            ],
        }
        try:
            tokenizer = GPT2Tokenizer.from_pretrained(prompt_source, local_files_only=True)
            llm_model = self._get_llm_model()
            embedding = self._get_input_embeddings_module(llm_model)
            with torch.no_grad():
                for task, texts in query_texts.items():
                    if task not in self.llm_semantic_queries:
                        continue
                    vectors = []
                    for text in texts[: self.num_llm_query_tokens]:
                        ids = tokenizer.encode(text, add_special_tokens=False)
                        if not ids:
                            continue
                        token_ids = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
                        vectors.append(embedding(token_ids).mean(dim=0).detach().float().cpu())
                    if vectors:
                        init = torch.stack(vectors, dim=0)
                        rows = min(init.shape[0], self.llm_semantic_queries[task].shape[0])
                        self.llm_semantic_queries[task].data[:rows].copy_(
                            init[:rows].to(
                                self.llm_semantic_queries[task].device,
                                self.llm_semantic_queries[task].dtype,
                            )
                        )
            print('Initialized LLM semantic query prompts')
        except Exception as e:
            print(f'Failed to initialize LLM semantic query prompts: {e}')

    def _init_llm_boundary_prototypes(self):
        if not self.use_llm_boundary_feedback or not self.llm_is_gpt2:
            return
        prompt_source = self.llm_path if os.path.exists(self.llm_path) else None
        if prompt_source is None:
            return
        boundary_texts = [
            'straight movement',
            'turning movement',
            'slow stop',
            'fast movement',
            'accelerating',
            'decelerating',
            'road transition',
            'approaching destination',
        ]
        try:
            tokenizer = GPT2Tokenizer.from_pretrained(prompt_source, local_files_only=True)
            llm_model = self._get_llm_model()
            embedding = self._get_input_embeddings_module(llm_model)
            vectors = []
            with torch.no_grad():
                for text in boundary_texts:
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if not ids:
                        continue
                    token_ids = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
                    vectors.append(embedding(token_ids).mean(dim=0).detach().float().cpu())
            if vectors:
                prototypes = torch.stack(vectors, dim=0)
                self.llm_boundary_prototypes = prototypes.to(
                    device=self.llm_boundary_prototypes.device,
                    dtype=torch.float32,
                )
                print(f'Initialized LLM boundary prototypes: {self.llm_boundary_prototypes.shape[0]}')
        except Exception as e:
            print(f'Failed to initialize LLM boundary prototypes: {e}')

    def _build_llm_boundary_feedback(self, point_semantics: torch.Tensor) -> Optional[torch.Tensor]:
        if (
            not self.use_llm_boundary_feedback
            or self.llm_boundary_prototypes is None
            or self.llm_boundary_prototypes.numel() == 0
            or point_semantics.shape[1] <= 1
        ):
            return None

        prototypes = self.llm_boundary_prototypes.to(
            device=point_semantics.device,
            dtype=point_semantics.dtype,
        )
        point_norm = torch.nn.functional.normalize(point_semantics, dim=-1)
        proto_norm = torch.nn.functional.normalize(prototypes, dim=-1)
        semantic_logits = torch.matmul(point_norm, proto_norm.t())
        semantic_probs = torch.softmax(semantic_logits, dim=-1)

        prev_probs = semantic_probs[:, :-1, :]
        next_probs = semantic_probs[:, 1:, :]
        prob_delta = torch.abs(next_probs - prev_probs)
        pair_probs = 0.5 * (prev_probs + next_probs)
        entropy = -(pair_probs * torch.log(pair_probs.clamp_min(1e-6))).sum(dim=-1)
        entropy = entropy / max(float(prototypes.shape[0]), 1.0)
        feedback = torch.stack([
            prob_delta.mean(dim=-1),
            prob_delta.max(dim=-1).values,
            pair_probs.max(dim=-1).values,
            1.0 - entropy.clamp(max=1.0),
        ], dim=-1)
        return torch.tanh(feedback)

    def _build_motion_event_features(self, tokens, token_lengths, valid_mask, valid_count):
        B, N, L, F = tokens.shape
        valid_token_lengths = token_lengths[token_lengths > 0].to(torch.float32)
        token_avg_len = valid_token_lengths.mean() if valid_token_lengths.numel() > 0 else token_lengths.new_tensor(0.0, dtype=torch.float32)
        token_avg_count = (token_lengths > 0).sum(dim=1).to(torch.float32).mean()
        device = tokens.device
        dtype = tokens.dtype

        def zeros():
            return torch.zeros(B, N, device=device, dtype=dtype)

        if F > 8:
            speed = tokens[:, :, :, 8]
            speed_mean = (speed * valid_mask).sum(dim=2) / valid_count
            speed_std = torch.sqrt((((speed - speed_mean.unsqueeze(-1)) ** 2) * valid_mask).sum(dim=2) / valid_count + 1e-6)
            stop_ratio = ((speed.abs() < 1e-3).to(dtype) * valid_mask).sum(dim=2) / valid_count
        else:
            speed_mean = zeros(); speed_std = zeros(); stop_ratio = zeros()

        if F > 9:
            accel = tokens[:, :, :, 9]
            accel_mean = (accel * valid_mask).sum(dim=2) / valid_count
            accel_abs = (accel.abs() * valid_mask).sum(dim=2) / valid_count
        else:
            accel_mean = zeros(); accel_abs = zeros()

        last_idx = (token_lengths - 1).clamp(min=0)
        gather_idx = last_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, F)
        last_points = torch.gather(tokens, 2, gather_idx).squeeze(2)
        first_points = tokens[:, :, 0, :]

        if F > 10:
            heading_delta = (last_points[:, :, 10] - first_points[:, :, 10]).abs()
            heading_delta = torch.remainder(heading_delta, 360.0)
            turn_mag = torch.minimum(heading_delta, 360.0 - heading_delta) / 180.0
        else:
            turn_mag = zeros()

        if F > 1 and L > 1:
            road_ids = tokens[:, :, :, 1]
            road_change = (road_ids[:, :, 1:] != road_ids[:, :, :-1]).to(dtype)
            pair_mask = (
                torch.arange(L - 1, device=device).view(1, 1, L - 1)
                < (token_lengths - 1).clamp(min=0).unsqueeze(-1)
            ).to(dtype)
            road_change_rate = (road_change * pair_mask).sum(dim=2) / pair_mask.sum(dim=2).clamp(min=1.0)
        else:
            road_change_rate = zeros()

        if F > 4:
            dx = (last_points[:, :, 3] - first_points[:, :, 3]) * 96000.0
            dy = (last_points[:, :, 4] - first_points[:, :, 4]) * 111000.0
            displacement = torch.sqrt(dx ** 2 + dy ** 2 + 1e-6)
            displacement_norm = torch.log1p(displacement.clamp(min=0.0)) / 10.0
        else:
            displacement_norm = zeros()

        if F > 7:
            duration = (last_points[:, :, 7] - first_points[:, :, 7]).abs()
            duration_norm = torch.log1p(duration.clamp(min=0.0)) / 10.0
        else:
            duration_norm = zeros()

        len_norm = torch.log1p(token_lengths.to(dtype)) / torch.log(torch.tensor(33.0, device=device, dtype=dtype))
        rel_pos = torch.arange(N, device=device, dtype=dtype).view(1, N).expand(B, N) / max(N - 1, 1)
        features = torch.stack([
            speed_mean,
            speed_std,
            accel_mean,
            accel_abs,
            turn_mag,
            stop_ratio,
            road_change_rate,
            displacement_norm + duration_norm,
            len_norm + rel_pos,
        ], dim=-1)
        return features

    def _build_motion_event_targets(self, event_features):
        speed_mean = event_features[..., 0]
        speed_std = event_features[..., 1]
        accel_mean = event_features[..., 2]
        accel_abs = event_features[..., 3]
        turn_mag = event_features[..., 4]
        stop_ratio = event_features[..., 5]
        road_change_rate = event_features[..., 6]
        move_extent = event_features[..., 7]
        rel_len_pos = event_features[..., 8]
        targets = torch.zeros_like(speed_mean, dtype=torch.long)
        targets = torch.where(turn_mag > 0.28, torch.full_like(targets, 1), targets)
        targets = torch.where(stop_ratio > 0.25, torch.full_like(targets, 2), targets)
        targets = torch.where(speed_mean > speed_mean.detach().mean(dim=1, keepdim=True) + speed_std.detach(), torch.full_like(targets, 3), targets)
        targets = torch.where(accel_mean > 0.05, torch.full_like(targets, 4), targets)
        targets = torch.where(accel_mean < -0.05, torch.full_like(targets, 5), targets)
        targets = torch.where(road_change_rate > 0.35, torch.full_like(targets, 6), targets)
        targets = torch.where((rel_len_pos > 0.75) & (move_extent < 0.45), torch.full_like(targets, 7), targets)
        return targets

    def forward(
        self,
        trajectory: torch.Tensor,       # [B, seq_len, feature_dim]
        task: str = 'tte',
        return_embeddings: bool = False,
        lightweight_only: bool = False,
    ) -> Dict[str, torch.Tensor]:

        batch_size = trajectory.shape[0]
        device = trajectory.device

        # [1] Motion-state tokenization
        token_coords = None
        token_lengths = None

        boundary_loss = None
        boundary_context = None
        if (
            self.tokenization_mode in {'dynamic_llm_guided', 'dynamic_llm_peak', 'dynamic_anchor_peak', 'dynamic_budget_peak', 'dynamic_event_coherent', 'dynamic_semantic_event', 'dynamic_event_purity', 'dynamic_event_anchor_purity', 'dynamic_semantic_overlap', 'dynamic_multiscale_changepoint', 'dynamic_hierarchical_changepoint'}
            and self.boundary_point_encoder is not None
            and self.boundary_context_projector is not None
        ):
            point_semantics = self.boundary_point_encoder(trajectory[:, :, :12])
            global_context = point_semantics.mean(dim=1)
            if self.use_motion_event_semantics and self.motion_event_llm_embeds is not None:
                motion_anchor_context = self.motion_event_llm_embeds.mean(dim=0).to(global_context.dtype).unsqueeze(0)
                global_context = global_context + motion_anchor_context
            if self.use_semantic_llm_grounding and self.semantic_anchor_embeds is not None:
                anchor_context = self.semantic_anchor_embeds.mean(dim=0).to(global_context.dtype).unsqueeze(0)
                global_context = global_context + anchor_context
            if point_semantics.shape[1] > 1 and self.boundary_pair_context_projector is not None:
                pair_mean = 0.5 * (point_semantics[:, :-1, :] + point_semantics[:, 1:, :])
                pair_delta = torch.abs(point_semantics[:, 1:, :] - point_semantics[:, :-1, :])
                pair_global = global_context.unsqueeze(1).expand(-1, pair_mean.shape[1], -1)
                boundary_context = self.boundary_pair_context_projector(
                    torch.cat([pair_mean, pair_delta, pair_global], dim=-1)
                )
                llm_feedback = self._build_llm_boundary_feedback(point_semantics)
                if llm_feedback is not None:
                    boundary_context = torch.tanh(
                        boundary_context + self.llm_boundary_feedback_scale * llm_feedback
                    )
            else:
                boundary_context = self.boundary_context_projector(global_context)

        if self.tokenizer is not None:
            token_output = self.tokenizer(trajectory, boundary_context=boundary_context)
            tokens = token_output['tokens']          # [B, N, L, F]
            token_lengths = token_output.get('token_lengths_tensor')
            boundary_loss = token_output.get('boundary_loss')
        else:
            # Without segmentation, each point is a separate token.
            # tokens: [B, seq_len, 1, F], N=seq_len, L=1
            tokens = trajectory.unsqueeze(2)         # [B, seq_len, 1, F]
            token_lengths = torch.ones(
                trajectory.shape[0], trajectory.shape[1],
                device=device, dtype=torch.long
            )

        B, N, L, F = tokens.shape
        valid_token_lengths = token_lengths[token_lengths > 0].to(torch.float32)
        token_avg_len = (
            valid_token_lengths.mean()
            if valid_token_lengths.numel() > 0
            else token_lengths.new_tensor(0.0, dtype=torch.float32)
        )
        token_avg_count = (token_lengths > 0).sum(dim=1).to(torch.float32).mean()

        # [2] Extract motion statistics and encode primitives.
        if self.use_masked_dt_stats:
            valid_mask = (
                torch.arange(L, device=device).view(1, 1, L)
                < token_lengths.unsqueeze(-1)
            ).to(tokens.dtype)
        else:
            valid_mask = torch.ones(B, N, L, device=device, dtype=tokens.dtype)
        valid_count = valid_mask.sum(dim=2).clamp(min=1.0)

        def masked_mean(feat):
            return (feat * valid_mask).sum(dim=2) / valid_count

        def masked_std(feat, mean):
            var = ((feat - mean.unsqueeze(-1)) ** 2 * valid_mask).sum(dim=2) / valid_count
            return torch.sqrt(var + 1e-6)

        def masked_min(feat):
            masked = feat.masked_fill(valid_mask == 0, float('inf'))
            out = masked.min(dim=2).values
            return torch.where(torch.isfinite(out), out, torch.zeros_like(out))

        def masked_max(feat):
            masked = feat.masked_fill(valid_mask == 0, float('-inf'))
            out = masked.max(dim=2).values
            return torch.where(torch.isfinite(out), out, torch.zeros_like(out))

        feat_list = []
        for feat_idx in [8, 9, 10]:  # speed, acceleration, heading_angle
            if F > feat_idx:
                feat = tokens[:, :, :, feat_idx]   # [B, N, L]
                mean = masked_mean(feat)
                feat_list.extend([mean, masked_std(feat, mean)])
                if self.dt_feature_mode == 'enhanced' and self.use_dt_minmax:
                    feat_list.extend([masked_min(feat), masked_max(feat)])
            else:
                zeros = torch.zeros(B, N, device=device)
                feat_list.extend([zeros, zeros])
                if self.dt_feature_mode == 'enhanced' and self.use_dt_minmax:
                    feat_list.extend([zeros, zeros])

        if self.dt_feature_mode == 'enhanced' and self.use_dt_geometric_features:
            if F > 7:
                lengths_idx = (token_lengths - 1).clamp(min=0)
                gather_idx = lengths_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, F)
                last_points = torch.gather(tokens, 2, gather_idx).squeeze(2)
                first_points = tokens[:, :, 0, :]

                delta_lng = last_points[:, :, 3] - first_points[:, :, 3]
                delta_lat = last_points[:, :, 4] - first_points[:, :, 4]
                duration = last_points[:, :, 7] - first_points[:, :, 7]

                if L > 1:
                    step_dx = tokens[:, :, 1:, 3] - tokens[:, :, :-1, 3]
                    step_dy = tokens[:, :, 1:, 4] - tokens[:, :, :-1, 4]
                    step_mask = (
                        torch.arange(L - 1, device=device).view(1, 1, L - 1)
                        < (token_lengths - 1).clamp(min=0).unsqueeze(-1)
                    ).to(tokens.dtype)
                    path_length = (torch.sqrt(step_dx ** 2 + step_dy ** 2 + 1e-6) * step_mask).sum(dim=2)
                else:
                    path_length = torch.zeros(B, N, device=device)

                feat_list.extend([delta_lng, delta_lat, duration, path_length])
            else:
                zeros = torch.zeros(B, N, device=device)
                feat_list.extend([zeros, zeros, zeros, zeros])

        token_features = torch.stack(feat_list, dim=2)  # [B, N, token_feature_dim]
        if not self.use_stat_features:
            token_features = torch.zeros_like(token_features)

        road_structure_features = None
        if self.use_road_structure_encoder:
            if F > 1:
                road_ids = tokens[:, :, :, 1]
                road_valid = valid_mask
                if L > 1:
                    road_change = (road_ids[:, :, 1:] != road_ids[:, :, :-1]).to(tokens.dtype)
                    pair_mask = (
                        torch.arange(L - 1, device=device).view(1, 1, L - 1)
                        < (token_lengths - 1).clamp(min=0).unsqueeze(-1)
                    ).to(tokens.dtype)
                    transition_count = (road_change * pair_mask).sum(dim=2)
                    pair_count = pair_mask.sum(dim=2).clamp(min=1.0)
                    change_rate = transition_count / pair_count
                    if F > 8:
                        transition_speed = (tokens[:, :, 1:, 8].abs() * road_change * pair_mask).sum(dim=2) / transition_count.clamp(min=1.0)
                    else:
                        transition_speed = torch.zeros(B, N, device=device)
                else:
                    transition_count = torch.zeros(B, N, device=device)
                    change_rate = torch.zeros(B, N, device=device)
                    transition_speed = torch.zeros(B, N, device=device)
                last_idx = (token_lengths - 1).clamp(min=0)
                gather_idx = last_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, F)
                last_points_for_road = torch.gather(tokens, 2, gather_idx).squeeze(2)
                first_road = tokens[:, :, 0, 1]
                last_road = last_points_for_road[:, :, 1]
                endpoint_changed = (first_road != last_road).to(tokens.dtype)
                road_stability = 1.0 - change_rate
                len_feature = torch.log1p(token_lengths.to(tokens.dtype)) / 5.0
                # City-transferable pattern features, not raw road-id embeddings.
                road_features = [
                    change_rate,
                    road_stability,
                    endpoint_changed,
                    torch.log1p(transition_count) / 3.0,
                    transition_speed,
                    len_feature,
                ]
                if self.road_structure_feature_mode == 'spatiotemporal':
                    first_points_st = tokens[:, :, 0, :]
                    last_points_st = last_points_for_road
                    if F > 7:
                        duration = (last_points_st[:, :, 7] - first_points_st[:, :, 7]).abs()
                        duration_norm = torch.log1p(duration.clamp(min=0.0)) / 5.0
                        start_time = first_points_st[:, :, 7]
                    else:
                        duration_norm = torch.zeros(B, N, device=device)
                        start_time = torch.zeros(B, N, device=device)
                    if F > 8:
                        speed_vals = tokens[:, :, :, 8]
                        speed_mean = (speed_vals * road_valid).sum(dim=2) / valid_count
                        speed_var = (((speed_vals - speed_mean.unsqueeze(-1)) ** 2) * road_valid).sum(dim=2) / valid_count
                        speed_std = torch.sqrt(speed_var + 1e-6)
                        stop_ratio = ((speed_vals.abs() < 1e-3).to(tokens.dtype) * road_valid).sum(dim=2) / valid_count
                    else:
                        speed_mean = torch.zeros(B, N, device=device)
                        speed_std = torch.zeros(B, N, device=device)
                        stop_ratio = torch.zeros(B, N, device=device)
                    if F > 9:
                        accel_vals = tokens[:, :, :, 9]
                        accel_abs_mean = (accel_vals.abs() * road_valid).sum(dim=2) / valid_count
                    else:
                        accel_abs_mean = torch.zeros(B, N, device=device)
                    if F > 10:
                        heading_vals = tokens[:, :, :, 10]
                        heading_start = heading_vals[:, :, 0]
                        last_idx_heading = (token_lengths - 1).clamp(min=0).unsqueeze(-1)
                        heading_end = torch.gather(heading_vals, 2, last_idx_heading).squeeze(-1)
                        turn_magnitude = (heading_end - heading_start).abs()
                    else:
                        turn_magnitude = torch.zeros(B, N, device=device)
                    if F > 4:
                        dx = (last_points_st[:, :, 3] - first_points_st[:, :, 3]) * 96000.0
                        dy = (last_points_st[:, :, 4] - first_points_st[:, :, 4]) * 111000.0
                        straight_dist = torch.sqrt(dx ** 2 + dy ** 2 + 1e-6)
                        straight_norm = torch.log1p(straight_dist) / 10.0
                    else:
                        straight_norm = torch.zeros(B, N, device=device)
                    time_features = [
                        duration_norm,
                        speed_mean,
                        speed_std,
                        stop_ratio,
                        accel_abs_mean,
                        turn_magnitude,
                        straight_norm,
                        start_time,
                    ]
                    road_features.extend(time_features)
                road_structure_features = torch.stack(road_features, dim=-1)
                road_structure_features = road_structure_features * (token_lengths > 0).to(tokens.dtype).unsqueeze(-1)
            else:
                road_structure_features = torch.zeros(B, N, self.road_structure_dim, device=device, dtype=tokens.dtype)
            if self.road_structure_mode in {'concat', 'both'}:
                token_features = torch.cat([token_features, road_structure_features], dim=-1)

        if self.dt_encoder_variant in {'motion_v2', 'motion_v3'} and self.motion_point_encoder is not None:
            first_points = tokens[:, :, 0, :]
            if self.motion_use_relative_features:
                rel_lng = tokens[:, :, :, 3] - first_points[:, :, None, 3] if F > 3 else torch.zeros(B, N, L, device=device)
                rel_lat = tokens[:, :, :, 4] - first_points[:, :, None, 4] if F > 4 else torch.zeros(B, N, L, device=device)
                rel_time = tokens[:, :, :, 7] - first_points[:, :, None, 7] if F > 7 else torch.zeros(B, N, L, device=device)
            else:
                rel_lng = torch.zeros(B, N, L, device=device)
                rel_lat = torch.zeros(B, N, L, device=device)
                rel_time = torch.zeros(B, N, L, device=device)
            speed = tokens[:, :, :, 8] if F > 8 else torch.zeros(B, N, L, device=device)
            accel = tokens[:, :, :, 9] if F > 9 else torch.zeros(B, N, L, device=device)
            heading = tokens[:, :, :, 10] if F > 10 else torch.zeros(B, N, L, device=device)

            step_dx = torch.zeros(B, N, L, device=device)
            step_dy = torch.zeros(B, N, L, device=device)
            heading_delta = torch.zeros(B, N, L, device=device)
            if L > 1:
                step_dx[:, :, 1:] = tokens[:, :, 1:, 3] - tokens[:, :, :-1, 3] if F > 3 else 0
                step_dy[:, :, 1:] = tokens[:, :, 1:, 4] - tokens[:, :, :-1, 4] if F > 4 else 0
                if F > 10:
                    heading_delta[:, :, 1:] = tokens[:, :, 1:, 10] - tokens[:, :, :-1, 10]
            step_dist = torch.sqrt(step_dx ** 2 + step_dy ** 2 + 1e-6)

            motion_seq = torch.stack([
                rel_lng, rel_lat, rel_time, speed, accel, heading, step_dist, heading_delta
            ], dim=-1)
            motion_seq = motion_seq * valid_mask.unsqueeze(-1)
            motion_hidden = self.motion_point_encoder(motion_seq)
            motion_mask = valid_mask.unsqueeze(-1)
            motion_mean = (motion_hidden * motion_mask).sum(dim=2) / valid_count.unsqueeze(-1)
            motion_max = motion_hidden.masked_fill(motion_mask == 0, float('-inf')).max(dim=2).values
            motion_max = torch.where(torch.isfinite(motion_max), motion_max, torch.zeros_like(motion_max))
            motion_attn = None
            if self.motion_attention_scorer is not None:
                motion_scores = self.motion_attention_scorer(motion_hidden).squeeze(-1)
                motion_scores = motion_scores.masked_fill(valid_mask == 0, float('-inf'))
                motion_weights = torch.softmax(motion_scores, dim=2).unsqueeze(-1)
                motion_attn = (motion_hidden * motion_weights).sum(dim=2)

            if self.dt_encoder_variant == 'motion_v3' and self.motion_temporal_encoder is not None:
                temporal_in = motion_hidden.view(B * N, L, -1).transpose(1, 2)
                temporal_out = self.motion_temporal_encoder(temporal_in).transpose(1, 2).view(B, N, L, -1)
                temporal_out = temporal_out * motion_mask
                temporal_mean = (temporal_out * motion_mask).sum(dim=2) / valid_count.unsqueeze(-1)

                last_idx = (token_lengths - 1).clamp(min=0)
                gather_idx = last_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, temporal_out.shape[-1])
                temporal_last = torch.gather(temporal_out, 2, gather_idx).squeeze(2)
                token_features = torch.cat([token_features, motion_mean, motion_max, temporal_mean + temporal_last], dim=-1)
            else:
                motion_parts = [token_features, motion_mean]
                if self.motion_use_max_pool:
                    motion_parts.append(motion_max)
                if motion_attn is not None:
                    motion_parts.append(motion_attn)
                token_features = torch.cat(motion_parts, dim=-1)

        token_embeds = self.token_encoder(token_features)  # [B, N, hidden_dim]

        token_valid_mask = (token_lengths > 0) if token_lengths is not None else torch.ones(B, N, device=device, dtype=torch.bool)
        segment_residual_token_count = token_embeds.shape[1]
        segment_residual_start = 0
        segment_residual_mask_start = 0
        point_backbone_token_count = 0
        segment_residual_mask = token_valid_mask.clone()
        motion_event_probs = None
        motion_event_logits = None
        motion_event_targets = None
        if (self.use_motion_event_semantics or self.use_llm_semantic_teacher) and self.motion_event_classifier is not None:
            event_features = self._build_motion_event_features(tokens, token_lengths, valid_mask, valid_count)
            motion_event_targets = self._build_motion_event_targets(event_features)
            motion_event_logits = self.motion_event_classifier(event_features)
            event_logits = motion_event_logits / max(self.motion_event_temperature, 1e-4)
            event_logits = event_logits.masked_fill(~token_valid_mask.unsqueeze(-1), -1e4)
            motion_event_probs = torch.softmax(event_logits, dim=-1)
            if self.use_motion_event_semantics and self.use_motion_event_token_fusion:
                event_hidden = torch.matmul(motion_event_probs.to(self.motion_event_hidden_embeds.dtype), self.motion_event_hidden_embeds)
                event_hidden = event_hidden.to(token_embeds.dtype)
                event_gate = self.motion_event_token_gate(torch.cat([token_embeds, event_hidden], dim=-1))
                token_embeds = self.motion_event_token_norm(token_embeds + self.motion_event_residual * event_gate * event_hidden)
                token_embeds = token_embeds * token_valid_mask.to(token_embeds.dtype).unsqueeze(-1)

        if (
            self.use_road_structure_encoder
            and road_structure_features is not None
            and self.road_structure_encoder is not None
            and self.road_structure_mode in {'gated', 'context', 'both'}
        ):
            road_hidden = self.road_structure_encoder(road_structure_features)
            if self.road_structure_mode in {'gated', 'both'}:
                road_gate = self.road_structure_gate(torch.cat([token_embeds, road_hidden], dim=-1))
                if self.road_gate_tail_k > 0:
                    idx = torch.arange(token_embeds.shape[1], device=device).view(1, -1)
                    valid_counts = token_valid_mask.long().sum(dim=1, keepdim=True)
                    tail_start = (valid_counts - self.road_gate_tail_k).clamp(min=0)
                    tail_mask = (idx >= tail_start) & token_valid_mask
                    road_gate = road_gate * tail_mask.to(road_gate.dtype).unsqueeze(-1)
                token_embeds = token_embeds + self.road_gate_scale * road_gate * road_hidden
            if self.road_structure_mode == 'context':
                road_mask = token_valid_mask.to(token_embeds.dtype).unsqueeze(-1)
                road_context = (road_hidden * road_mask).sum(dim=1) / road_mask.sum(dim=1).clamp(min=1.0)
                road_context = self.road_context_norm(road_context).unsqueeze(1)
                token_embeds = torch.cat([road_context, token_embeds], dim=1)
                context_mask = torch.ones(B, 1, device=device, dtype=torch.bool)
                token_valid_mask = torch.cat([context_mask, token_valid_mask], dim=1)
                segment_residual_start += context_mask.shape[1]

        if (
            self.use_point_context_tokens
            or self.use_point_detail_tokens
            or self.use_dual_path_point_backbone
        ) and self.point_context_encoder is not None:
            point_feats = trajectory[:, :, :12]
            point_hidden = self.point_context_encoder(point_feats)
            if self.use_dual_path_point_backbone and self.tokenization_mode not in {'fixed', 'none'}:
                point_backbone = point_hidden[:, ::self.dual_path_point_stride, :]
                point_backbone = self.point_context_norm(point_backbone)
                point_backbone_token_count = point_backbone.shape[1]
                # Keep point-level evidence after semantic segments so the
                # later LLM-length trimming preserves fine-grained anchors.
                token_embeds = torch.cat([token_embeds, point_backbone], dim=1)
                point_backbone_mask = torch.ones(B, point_backbone_token_count, device=device, dtype=torch.bool)
                token_valid_mask = torch.cat([token_valid_mask, point_backbone_mask], dim=1)
            point_extra = []
            if self.use_point_context_tokens:
                global_token = point_hidden.mean(dim=1)
                tail_k = min(self.point_context_k, point_hidden.shape[1])
                tail_token = point_hidden[:, -tail_k:, :].mean(dim=1)
                point_extra.append(torch.stack([global_token, tail_token], dim=1))
            if self.use_point_detail_tokens:
                sampled = point_hidden[:, ::self.point_detail_stride, :]
                if self.point_detail_tail_k > 0:
                    tail_detail = point_hidden[:, -min(self.point_detail_tail_k, point_hidden.shape[1]):, :]
                    sampled = torch.cat([sampled, tail_detail], dim=1)
                point_extra.append(sampled)
            if point_extra:
                point_tokens = torch.cat(point_extra, dim=1)
                point_tokens = self.point_context_norm(point_tokens)
                # Append detail tokens after dynamic segments so max-length truncation keeps them.
                token_embeds = torch.cat([token_embeds, point_tokens], dim=1)
                point_mask = torch.ones(B, point_tokens.shape[1], device=device, dtype=torch.bool)
                token_valid_mask = torch.cat([token_valid_mask, point_mask], dim=1)

        if self.drop_tokenized_segment_path and segment_residual_token_count > 0:
            segment_end = segment_residual_start + segment_residual_token_count
            before_segments = token_embeds[:, :segment_residual_start, :]
            after_segments = token_embeds[:, segment_end:, :]
            token_embeds = torch.cat([before_segments, after_segments], dim=1)
            before_mask = token_valid_mask[:, :segment_residual_start]
            after_mask = token_valid_mask[:, segment_end:]
            token_valid_mask = torch.cat([before_mask, after_mask], dim=1)
            segment_residual_token_count = 0
            segment_residual_start = min(segment_residual_start, token_embeds.shape[1])

        if self.use_virtual_anchors and self.virtual_anchors is not None:
            anchor_summary = (token_embeds * token_valid_mask.to(token_embeds.dtype).unsqueeze(-1)).sum(dim=1) / token_valid_mask.to(token_embeds.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
            anchor_context = self.virtual_anchor_context(anchor_summary).unsqueeze(1)
            anchor_gate = self.virtual_anchor_gate(anchor_summary).unsqueeze(1)
            anchors = self.virtual_anchors.unsqueeze(0).expand(B, -1, -1)
            anchors = self.virtual_anchor_norm(anchors + anchor_gate * anchor_context)
            token_embeds = torch.cat([anchors, token_embeds], dim=1)
            anchor_mask = torch.ones(B, self.num_virtual_anchors, device=device, dtype=torch.bool)
            token_valid_mask = torch.cat([anchor_mask, token_valid_mask], dim=1)
            if token_coords is not None:
                pad_coords = torch.zeros(B, self.num_virtual_anchors, token_coords.shape[-1], device=device, dtype=token_coords.dtype)
                token_coords = torch.cat([pad_coords, token_coords], dim=1)

        if self.use_multiscale_fusion and self.ms_global_attn is not None:
            ms_mask = token_valid_mask.to(token_embeds.dtype).unsqueeze(-1)
            conv_in = (token_embeds * ms_mask).transpose(1, 2)
            local3 = self.ms_local_conv3(conv_in).transpose(1, 2)
            local5 = self.ms_local_conv5(conv_in).transpose(1, 2)
            global_ctx, _ = self.ms_global_attn(
                token_embeds,
                token_embeds,
                token_embeds,
                key_padding_mask=~token_valid_mask,
                need_weights=False,
            )
            fusion_context = (local3 + local5 + global_ctx) / 3.0
            global_summary = (global_ctx * ms_mask).sum(dim=1, keepdim=True) / ms_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            global_summary = global_summary.expand_as(token_embeds)
            fusion_gate = self.ms_fusion_gate(torch.cat([token_embeds, local3, global_ctx, global_summary], dim=-1))
            residual_gate = torch.sigmoid(self.ms_fusion_residual_gate).to(token_embeds.dtype)
            segment_length_gate = torch.zeros_like(ms_mask)
            if token_lengths is not None and segment_residual_token_count > 0:
                segment_start_for_fusion = segment_residual_start
                if self.use_virtual_anchors and self.virtual_anchors is not None:
                    segment_start_for_fusion += self.num_virtual_anchors
                segment_end_for_fusion = min(
                    segment_start_for_fusion + segment_residual_token_count,
                    token_embeds.shape[1],
                )
                if segment_end_for_fusion > segment_start_for_fusion:
                    source_lengths = token_lengths[:, : segment_end_for_fusion - segment_start_for_fusion]
                    length_scale = max(float(self.max_segment_len - 1), 1.0)
                    length_gate = ((source_lengths.to(token_embeds.dtype) - 1.0) / length_scale).clamp(0.0, 1.0)
                    segment_length_gate[:, segment_start_for_fusion:segment_end_for_fusion, :] = length_gate.unsqueeze(-1)
            token_embeds = self.ms_fusion_norm(
                token_embeds
                + self.multiscale_fusion_scale
                * residual_gate
                * segment_length_gate
                * fusion_gate
                * fusion_context
            )
            token_embeds = token_embeds * ms_mask

        # ===== [5] Motion primitives -> LLM tokens =====
        reprogrammed = self.primitive_language_bridge(token_embeds, token_valid_mask, task=task)  # [B, N, d_model]
        raw_reprogrammed = reprogrammed

        if self.use_motion_event_semantics and self.use_motion_event_llm_fusion and motion_event_probs is not None and self.motion_event_llm_embeds is not None:
            event_semantic = torch.matmul(motion_event_probs.to(self.motion_event_llm_embeds.dtype), self.motion_event_llm_embeds)
            event_semantic = event_semantic.to(reprogrammed.dtype)
            if event_semantic.size(1) != reprogrammed.size(1):
                if event_semantic.size(1) < reprogrammed.size(1):
                    pad_len = reprogrammed.size(1) - event_semantic.size(1)
                    pad = torch.zeros(
                        event_semantic.size(0), pad_len, event_semantic.size(-1),
                        device=event_semantic.device, dtype=event_semantic.dtype,
                    )
                    event_semantic = torch.cat([event_semantic, pad], dim=1)
                else:
                    event_semantic = event_semantic[:, :reprogrammed.size(1), :]
            event_llm_gate = self.motion_event_llm_gate(torch.cat([reprogrammed, event_semantic], dim=-1))
            reprogrammed = self.motion_event_llm_norm(reprogrammed + self.motion_event_residual * event_llm_gate * event_semantic)
            reprogrammed = reprogrammed * token_valid_mask.to(reprogrammed.dtype).unsqueeze(-1)

        if self.use_semantic_llm_grounding and self.semantic_anchor_classifier is not None:
            temp = max(float(self.semantic_anchor_temperature), 1e-4)
            anchor_logits = self.semantic_anchor_classifier(token_embeds) / temp
            anchor_probs = torch.softmax(anchor_logits, dim=-1)
            semantic_tokens = torch.matmul(anchor_probs.to(self.semantic_anchor_embeds.dtype), self.semantic_anchor_embeds)
            semantic_tokens = semantic_tokens.to(reprogrammed.dtype)
            residual_gate = self.semantic_token_gate(torch.cat([reprogrammed, semantic_tokens], dim=-1))
            reprogrammed = self.semantic_grounding_norm(
                semantic_tokens + self.semantic_anchor_residual * residual_gate * reprogrammed
            )

        semantic_event_tokens = None
        if (
            self.use_semantic_event_tokens
            and self.semantic_event_token_gate is not None
            and motion_event_probs is not None
            and self.motion_event_llm_embeds is not None
        ):
            # motion_event_probs is produced before optional point-context/detail
            # tokens are appended, so its mask must stay on the segment-token
            # prefix instead of the expanded LLM input mask.
            event_token_mask = token_valid_mask[:, :motion_event_probs.size(1)]
            event_mask = event_token_mask.to(motion_event_probs.dtype).unsqueeze(-1)
            event_denom = event_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            event_summary_probs = (motion_event_probs * event_mask).sum(dim=1) / event_denom.squeeze(1)
            base_event_tokens = self.motion_event_llm_embeds.to(reprogrammed.dtype).unsqueeze(0).expand(B, -1, -1)
            weighted_event_tokens = base_event_tokens * event_summary_probs.to(reprogrammed.dtype).unsqueeze(-1)
            global_event = weighted_event_tokens.sum(dim=1, keepdim=True)
            global_event = global_event.expand_as(weighted_event_tokens)
            event_gate = self.semantic_event_token_gate(torch.cat([weighted_event_tokens, global_event], dim=-1))
            semantic_event_tokens = self.semantic_event_token_norm(
                weighted_event_tokens + self.semantic_event_token_scale * event_gate * global_event
            )

        macro_context = None
        tte_baseline = None
        if self.use_macro_context_prompt or self.use_tte_dual_branch or self.use_tte_residual:
            first_obs = trajectory[:, 0, :]
            last_obs = trajectory[:, -1, :]
            tod = first_obs[:, 0].clamp(min=0.0, max=23.0) / 23.0 if trajectory.shape[-1] > 0 else torch.zeros(batch_size, device=device)
            weekday = first_obs[:, 5].clamp(min=0.0, max=6.0) / 6.0 if trajectory.shape[-1] > 5 else torch.zeros(batch_size, device=device)
            duration = (last_obs[:, 7] - first_obs[:, 7]).clamp(min=0.0) if trajectory.shape[-1] > 7 else torch.zeros(batch_size, device=device)
            dx_m = (last_obs[:, 3] - first_obs[:, 3]) * 96000.0 if trajectory.shape[-1] > 3 else torch.zeros(batch_size, device=device)
            dy_m = (last_obs[:, 4] - first_obs[:, 4]) * 111000.0 if trajectory.shape[-1] > 4 else torch.zeros(batch_size, device=device)
            straight_dist = torch.sqrt(dx_m ** 2 + dy_m ** 2 + 1e-6)
            if trajectory.shape[1] > 1 and trajectory.shape[-1] > 4:
                step_dx = (trajectory[:, 1:, 3] - trajectory[:, :-1, 3]) * 96000.0
                step_dy = (trajectory[:, 1:, 4] - trajectory[:, :-1, 4]) * 111000.0
                path_length = torch.sqrt(step_dx ** 2 + step_dy ** 2 + 1e-6).sum(dim=1)
            else:
                path_length = torch.zeros(batch_size, device=device)
            if trajectory.shape[-1] > 8:
                mean_speed = trajectory[:, :, 8].clamp(min=0.0).mean(dim=1)
            else:
                mean_speed = torch.zeros(batch_size, device=device)
            macro_context = torch.stack([
                tod,
                weekday,
                torch.log1p(duration) / 10.0,
                torch.log1p(straight_dist) / 10.0,
                torch.log1p(path_length) / 10.0,
                torch.log1p(mean_speed) / 5.0,
            ], dim=-1)
            tte_baseline = None

        # [6] Task prompts and GPT-2
        summary_mask = token_valid_mask.to(reprogrammed.dtype)
        summary_denom = summary_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        raw_trajectory_summary = (raw_reprogrammed * summary_mask.unsqueeze(-1)).sum(dim=1) / summary_denom
        trajectory_summary = (reprogrammed * summary_mask.unsqueeze(-1)).sum(dim=1) / summary_denom
        segment_residual_summary = None
        if self.use_segment_residual_readout and segment_residual_token_count > 0:
            segment_count = min(
                segment_residual_token_count,
                max(0, raw_reprogrammed.shape[1] - segment_residual_start),
            )
            segment_mask_end = segment_residual_mask_start + segment_count
            segment_residual_summary = self._build_segment_residual_summary(
                raw_reprogrammed[:, segment_residual_start:segment_residual_start + segment_count, :],
                segment_residual_mask[:, segment_residual_mask_start:segment_mask_end],
            )

        if lightweight_only:
            output = self._lightweight_search_embedding(reprogrammed, token_valid_mask, trajectory_summary)
            outputs = {'output': output}
            outputs['token_avg_len'] = token_avg_len.detach()
            outputs['token_avg_count'] = token_avg_count.detach()
            if boundary_loss is not None:
                outputs['boundary_loss'] = boundary_loss
            if (
                self.use_llm_semantic_teacher
                and motion_event_logits is not None
                and motion_event_targets is not None
            ):
                valid = token_valid_mask.reshape(-1)
                if valid.any():
                    outputs['llm_semantic_teacher_loss'] = torch.nn.functional.cross_entropy(
                        motion_event_logits.reshape(-1, motion_event_logits.shape[-1])[valid],
                        motion_event_targets.reshape(-1)[valid],
                    )
            if return_embeddings:
                outputs['token_embeds'] = token_embeds
                outputs['reprogrammed'] = reprogrammed
                outputs['token_valid_mask'] = token_valid_mask
                outputs['trajectory_summary'] = trajectory_summary
            return outputs

        if not self.use_llm_backbone:
            # Fair w/o-LLM path: keep tokenizer, segment encoder, primitive bridge,
            # prompts/task heads unchanged, but remove the Transformer backbone itself.
            placeholder_hidden = trajectory_summary.unsqueeze(1)
            hidden_states = torch.cat([reprogrammed, placeholder_hidden], dim=1)
            traj_start = 0
            traj_end = reprogrammed.shape[1]
            placeholder_idx = traj_end
            output = self.decoder(
                hidden_states,
                task,
                placeholder_idx,
                traj_start=traj_start,
                traj_end=traj_end,
                traj_token_mask=token_valid_mask,
                num_virtual_anchors=self.num_virtual_anchors if self.use_virtual_anchors else 0,
                macro_context=macro_context,
                tte_baseline=tte_baseline,
            )
            output = self._apply_semantic_residual_decoder(
                output,
                hidden_states,
                traj_start,
                traj_end,
                token_valid_mask,
                segment_residual_start,
                segment_residual_token_count,
                placeholder_hidden.squeeze(1),
                task,
            )
            output = self._apply_segment_residual_readout(
                output,
                placeholder_hidden.squeeze(1),
                segment_residual_summary,
                task,
            )
            output = self._apply_endpoint_dp_prior(
                output,
                trajectory,
                placeholder_hidden.squeeze(1),
                task,
            )
            outputs = {'output': output}
            outputs['token_avg_len'] = token_avg_len.detach()
            outputs['token_avg_count'] = token_avg_count.detach()
            if boundary_loss is not None:
                outputs['boundary_loss'] = boundary_loss
            if return_embeddings:
                outputs['token_embeds'] = token_embeds
                outputs['reprogrammed'] = reprogrammed
                outputs['token_valid_mask'] = token_valid_mask
                outputs['trajectory_summary'] = trajectory_summary
                outputs['hidden_states'] = hidden_states
            return outputs

        llm_model = self._get_llm_model()
        llm_dtype = next(llm_model.parameters()).dtype

        if (
            task in ['tte', 'regression']
            and self.use_bigcity_tte_style
            and self.bigcity_special_token is not None
            and self.bigcity_tte_prompt_ids.numel() > 0
        ):
            input_embeddings = self._get_input_embeddings_module(llm_model)
            prompt_ids = self.bigcity_tte_prompt_ids.to(device).unsqueeze(0).expand(batch_size, -1)
            instruction = input_embeddings(prompt_ids).to(reprogrammed.dtype)
            reg_token_ids = torch.ones(batch_size, device=device, dtype=torch.long)
            placeholder = self.bigcity_special_token(reg_token_ids).unsqueeze(1)
        elif (
            task == 'dp'
            and self.use_bigcity_dp_style
            and self.bigcity_special_token is not None
            and self.bigcity_dp_prompt_ids.numel() > 0
        ):
            input_embeddings = self._get_input_embeddings_module(llm_model)
            prompt_ids = self.bigcity_dp_prompt_ids.to(device).unsqueeze(0).expand(batch_size, -1)
            instruction = input_embeddings(prompt_ids).to(reprogrammed.dtype)
            reg_token_ids = torch.ones(batch_size, device=device, dtype=torch.long)
            placeholder = self.bigcity_special_token(reg_token_ids).unsqueeze(1)
        else:
            prompt_task = 'tte' if task == 'tte_semantic' else task
            prompt_output = self.task_prompt_encoder(prompt_task, batch_size, context_summary=trajectory_summary, macro_context=macro_context)
            instruction = prompt_output['instruction']   # [B, inst_len, d_model]
            placeholder = prompt_output['placeholder']   # [B, 1, d_model]

        # Stack the prompt, trajectory, optional event/query tokens and final readout.
        llm_query_tokens = None
        query_start = None
        query_end = None
        if self.use_llm_query_tokens and self.llm_semantic_queries is not None:
            query_task = task if task in self.llm_semantic_queries else ('search' if task in ['search', 'retrieval', 'embedding'] else 'tte')
            base_queries = self.llm_semantic_queries[query_task].unsqueeze(0).expand(batch_size, -1, -1)
            query_delta = self.llm_query_context(trajectory_summary).unsqueeze(1)
            query_gate = self.llm_query_gate(trajectory_summary).unsqueeze(-1)
            llm_query_tokens = self.llm_query_norm(base_queries + query_gate * query_delta)

        extra_query_len = 0 if llm_query_tokens is None else llm_query_tokens.shape[1]
        extra_event_len = 0 if semantic_event_tokens is None else semantic_event_tokens.shape[1]
        max_traj_tokens = max(
            self.max_seq_len - instruction.shape[1] - extra_event_len - extra_query_len - placeholder.shape[1],
            1,
        )
        if reprogrammed.shape[1] > max_traj_tokens:
            trimmed_tokens = reprogrammed.shape[1] - max_traj_tokens
            old_segment_start = segment_residual_start
            old_segment_end = segment_residual_start + segment_residual_token_count
            trimmed_segment_tokens = max(
                0,
                min(trimmed_tokens - old_segment_start, segment_residual_token_count),
            )
            reprogrammed = reprogrammed[:, -max_traj_tokens:, :]
            token_valid_mask = token_valid_mask[:, -max_traj_tokens:]
            segment_residual_start = max(old_segment_start - trimmed_tokens, 0)
            new_segment_end = max(min(old_segment_end - trimmed_tokens, max_traj_tokens), 0)
            segment_residual_token_count = max(0, new_segment_end - segment_residual_start)
            segment_residual_mask_start += trimmed_segment_tokens
            if motion_event_probs is not None:
                motion_event_probs = motion_event_probs[:, -max_traj_tokens:, :]

        sequence_parts = [instruction, reprogrammed]
        event_start = None
        event_end = None
        if semantic_event_tokens is not None:
            event_start = instruction.shape[1] + reprogrammed.shape[1]
            event_end = event_start + semantic_event_tokens.shape[1]
            sequence_parts.append(semantic_event_tokens)
        if llm_query_tokens is None:
            sequence_parts.append(placeholder)
        else:
            query_start = instruction.shape[1] + reprogrammed.shape[1] + extra_event_len
            query_end = query_start + llm_query_tokens.shape[1]
            sequence_parts.extend([llm_query_tokens, placeholder])
        combined = torch.cat(sequence_parts, dim=1)
        seq_len = combined.shape[1]
        placeholder_idx = seq_len - 1

        attention_mask = torch.ones(batch_size, seq_len, device=device, dtype=torch.long)

        combined = combined.to(llm_dtype)
        hidden_states = llm_model(
            inputs_embeds=combined,
            attention_mask=attention_mask,
            return_dict=True,
        ).last_hidden_state
        hidden_states = hidden_states.to(token_embeds.dtype)

        traj_start = instruction.shape[1]
        traj_end = traj_start + reprogrammed.shape[1]

        if self.use_llm_bypass_fusion and self.llm_bypass_gate_logit is not None:
            gate = torch.sigmoid(self.llm_bypass_gate_logit).to(hidden_states.dtype)
            hidden_states = hidden_states.clone()
            llm_traj = hidden_states[:, traj_start:traj_end, :]
            raw_traj = reprogrammed.to(llm_traj.dtype)
            traj_delta = self.llm_bypass_traj_norm(llm_traj - raw_traj)
            hidden_states[:, traj_start:traj_end, :] = raw_traj + gate * traj_delta
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            raw_placeholder = trajectory_summary.to(llm_placeholder.dtype)
            placeholder_delta = self.llm_bypass_placeholder_norm(llm_placeholder - raw_placeholder)
            hidden_states[:, placeholder_idx, :] = raw_placeholder + gate * placeholder_delta

        if self.use_semantic_llm_grounding and self.semantic_output_gate is not None:
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            gate = self.semantic_output_gate(torch.cat([llm_placeholder, raw_trajectory_summary.to(llm_placeholder.dtype)], dim=-1))
            fused_placeholder = self.semantic_grounding_norm(
                raw_trajectory_summary.to(llm_placeholder.dtype) + gate * llm_placeholder
            )
            hidden_states = hidden_states.clone()
            hidden_states[:, placeholder_idx, :] = fused_placeholder

        if self.use_llm_query_tokens and self.llm_query_output_gate is not None and query_start is not None:
            query_hidden = hidden_states[:, query_start:query_end, :].mean(dim=1)
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            gate = self.llm_query_output_gate(torch.cat([llm_placeholder, query_hidden], dim=-1))
            fused_placeholder = self.llm_query_norm(llm_placeholder + gate * query_hidden)
            hidden_states = hidden_states.clone()
            hidden_states[:, placeholder_idx, :] = fused_placeholder

        if event_start is not None and event_end is not None and self.semantic_event_token_norm is not None:
            event_hidden = hidden_states[:, event_start:event_end, :].mean(dim=1)
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            hidden_states = hidden_states.clone()
            hidden_states[:, placeholder_idx, :] = self.semantic_event_token_norm(
                llm_placeholder + self.semantic_event_token_scale * event_hidden
            )

        if self.use_cross_readout and self.cross_readout is not None:
            traj_hidden = hidden_states[:, traj_start:traj_end, :]
            query_task = task if task in self.readout_queries else ('search' if task in ['search', 'retrieval', 'embedding'] else 'tte')
            query = self.readout_queries[query_task].unsqueeze(0).expand(batch_size, -1, -1)
            query_delta = self.cross_readout_context(trajectory_summary).unsqueeze(1)
            query_gate = self.cross_readout_gate(trajectory_summary).unsqueeze(1)
            query = query + query_gate * query_delta
            readout, _ = self.cross_readout(
                query,
                traj_hidden,
                traj_hidden,
                key_padding_mask=~token_valid_mask,
            )
            readout = self.cross_readout_norm(query + readout)
            hidden_states = hidden_states.clone()
            hidden_states[:, placeholder_idx, :] = self.cross_readout_norm(
                hidden_states[:, placeholder_idx, :] + readout.squeeze(1)
            )

        raw_output_anchor = None
        if (
            self.use_llm_residual_verifier
            and self.llm_residual_context is not None
            and task in {'dp', 'interpolation'}
        ):
            raw_placeholder_idx = reprogrammed.shape[1]
            raw_hidden_states = torch.cat([reprogrammed, trajectory_summary.unsqueeze(1)], dim=1)
            raw_output_anchor = self.decoder(
                raw_hidden_states,
                task,
                raw_placeholder_idx,
                traj_start=0,
                traj_end=raw_placeholder_idx,
                traj_token_mask=token_valid_mask,
                num_virtual_anchors=self.num_virtual_anchors if self.use_virtual_anchors else 0,
                macro_context=macro_context,
                tte_baseline=tte_baseline,
            )

        # [8] Task decoding
        output = self.decoder(
            hidden_states,
            task,
            placeholder_idx,
            traj_start=traj_start,
            traj_end=traj_end,
            traj_token_mask=token_valid_mask,
            num_virtual_anchors=self.num_virtual_anchors if self.use_virtual_anchors else 0,
            macro_context=macro_context,
            tte_baseline=tte_baseline,
        )

        output = self._apply_semantic_residual_decoder(
            output,
            hidden_states,
            traj_start,
            traj_end,
            token_valid_mask,
            segment_residual_start,
            segment_residual_token_count,
            hidden_states[:, placeholder_idx, :],
            task,
        )

        if raw_output_anchor is not None and raw_output_anchor.shape == output.shape:
            anchor_gate = (
                torch.sigmoid(self.llm_bypass_gate_logit).to(output.dtype)
                if self.llm_bypass_gate_logit is not None
                else output.new_tensor(0.05)
            )
            output = raw_output_anchor + anchor_gate * (output - raw_output_anchor)

        output = self._apply_segment_residual_readout(
            output,
            hidden_states[:, placeholder_idx, :],
            segment_residual_summary,
            task,
        )

        if (
            self.use_motion_event_llm_readout
            and self.motion_event_readout_context is not None
            and motion_event_probs is not None
            and task in {'dp', 'interpolation'}
            and output.shape[-1] == 2
        ):
            traj_hidden = hidden_states[:, traj_start:traj_end, :]
            event_conf = motion_event_probs.max(dim=-1).values.to(traj_hidden.dtype)
            event_len = min(event_conf.size(1), traj_hidden.size(1), token_valid_mask.size(1))
            traj_hidden_for_event = traj_hidden[:, :event_len, :]
            event_conf = event_conf[:, :event_len]
            readout_mask = token_valid_mask[:, :event_len].to(traj_hidden.dtype)
            event_weights = event_conf * readout_mask
            denom = event_weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            event_context = (traj_hidden_for_event * event_weights.unsqueeze(-1)).sum(dim=1) / denom
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            raw_summary = raw_trajectory_summary.to(llm_placeholder.dtype)
            readout_context = self.motion_event_readout_context(torch.cat([llm_placeholder, event_context, raw_summary], dim=-1))
            readout_gate = torch.sigmoid(self.motion_event_readout_gate(readout_context))
            readout_delta = torch.tanh(self.motion_event_readout_head(readout_context)) * self.motion_event_readout_scale
            output = output + readout_gate * readout_delta

        if (
            self.use_llm_residual_verifier
            and self.llm_residual_context is not None
            and task in {'dp', 'interpolation'}
            and output.shape[-1] == 2
        ):
            llm_placeholder = hidden_states[:, placeholder_idx, :]
            raw_summary = raw_trajectory_summary.to(llm_placeholder.dtype)
            traj_summary = trajectory_summary.to(llm_placeholder.dtype)
            verifier_context = self.llm_residual_context(torch.cat([llm_placeholder, raw_summary, traj_summary], dim=-1))
            verifier_gate = torch.sigmoid(self.llm_residual_gate(verifier_context))
            verifier_delta = torch.tanh(self.llm_residual_head(verifier_context)) * self.llm_residual_scale
            output = output + verifier_gate * verifier_delta

        output = self._apply_endpoint_dp_prior(
            output,
            trajectory,
            hidden_states[:, placeholder_idx, :],
            task,
        )

        outputs = {'output': output}
        outputs['token_avg_len'] = token_avg_len.detach()
        outputs['token_avg_count'] = token_avg_count.detach()
        if boundary_loss is not None:
            outputs['boundary_loss'] = boundary_loss
        if (
            self.use_llm_semantic_teacher
            and motion_event_logits is not None
            and motion_event_targets is not None
        ):
            valid = token_valid_mask.reshape(-1)
            if valid.any():
                cls_loss = torch.nn.functional.cross_entropy(
                    motion_event_logits.reshape(-1, motion_event_logits.shape[-1])[valid],
                    motion_event_targets.reshape(-1)[valid],
                )
                outputs['llm_semantic_teacher_loss'] = cls_loss

        if return_embeddings:
            outputs['token_embeds'] = token_embeds
            outputs['reprogrammed'] = reprogrammed
            outputs['token_valid_mask'] = token_valid_mask
            outputs['trajectory_summary'] = trajectory_summary
            outputs['hidden_states'] = hidden_states

        return outputs

    # ------------------------------------------------------------------
    # Embedding utilities
    # ------------------------------------------------------------------

    def _lightweight_search_embedding(
        self,
        reprogrammed: torch.Tensor,
        token_valid_mask: torch.Tensor,
        trajectory_summary: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = token_valid_mask.to(reprogrammed.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_pool = (reprogrammed * mask.unsqueeze(-1)).sum(dim=1) / denom
        max_pool = reprogrammed.masked_fill(mask.unsqueeze(-1) == 0, float('-inf')).max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        if trajectory_summary is None:
            trajectory_summary = mean_pool
        fused = torch.cat([mean_pool, max_pool, trajectory_summary], dim=-1)
        return torch.nn.functional.normalize(self.lightweight_search_head(fused), p=2, dim=-1)

    def encode_trajectory(self, trajectory: torch.Tensor, task: str = 'search', lightweight_only: bool = False) -> torch.Tensor:
        """Encode a trajectory as a fixed-width retrieval vector."""
        return self.forward(trajectory, task=task, lightweight_only=lightweight_only)['output']

    def get_trainable_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
            'trainable_ratio': trainable / total if total > 0 else 0,
        }
