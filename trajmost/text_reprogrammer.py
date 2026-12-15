import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaStyleSequenceMixer(nn.Module):
    """A lightweight Mamba-style sequence mixer without external dependencies."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
        )
        self.state_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, token_mask=None):
        residual = x
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        gate = torch.sigmoid(gate)
        value = self.depthwise_conv(value.transpose(1, 2)).transpose(1, 2)
        state = torch.cumsum(self.state_proj(value), dim=1)
        out = self.out_proj(gate * torch.tanh(state))
        out = self.dropout(out)
        if token_mask is not None:
            out = out * token_mask.unsqueeze(-1).to(out.dtype)
        return self.norm(residual + out)


class PrimitiveLanguageBridge(nn.Module):
    """Bridge motion-primitive embeddings into the LLM token space."""

    def __init__(
        self,
        input_dim=128,
        d_model=768,
        dropout=0.1,
        reprogrammer_mode="linear",
        adapter_mode="mamba",
        use_adapter=True,
        adapter_layers=1,
        adapter_heads=4,
        num_heads=4,
    ):
        super().__init__()
        self.reprogrammer_mode = reprogrammer_mode
        self.adapter_mode = adapter_mode
        self.use_adapter = use_adapter

        if use_adapter:
            self.adapter_residual_gate = nn.Parameter(torch.tensor(-2.0))
            if adapter_mode == "transformer":
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=input_dim,
                    nhead=adapter_heads,
                    dim_feedforward=input_dim * 2,
                    dropout=dropout,
                    batch_first=True,
                )
                self.sequence_mixer = nn.TransformerEncoder(
                    encoder_layer,
                    num_layers=adapter_layers,
                )
            elif adapter_mode == "mlp":
                self.sequence_mixer = nn.Sequential(
                    nn.Linear(input_dim, input_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(input_dim, input_dim),
                )
            elif adapter_mode == "mamba":
                self.sequence_mixer = MambaStyleSequenceMixer(input_dim, dropout=dropout)
            else:
                self.sequence_mixer = nn.Identity()
        else:
            self.sequence_mixer = None
            self.adapter_residual_gate = None

        # Keep exact legacy parameter names for the plain linear projection path.
        if reprogrammer_mode == "linear":
            self.weight = nn.Parameter(torch.empty(d_model, input_dim))
            self.bias = nn.Parameter(torch.empty(d_model))
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in ** 0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            self.base_proj = None
            self.norm = None
            self.gate = None
            self.local_conv = None
            self.seq_mixer = None
            self.mlp = None
            self.bottleneck = None
            return

        self.base_proj = nn.Linear(input_dim, d_model)

        if reprogrammer_mode == "mlp":
            self.norm = nn.LayerNorm(d_model)
            self.gate = None
            self.local_conv = None
            self.seq_mixer = None
            self.bottleneck = None
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
        elif reprogrammer_mode == "gated":
            self.norm = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(nn.Linear(input_dim, d_model), nn.Sigmoid())
            self.local_conv = None
            self.seq_mixer = None
            self.mlp = None
            self.bottleneck = None
        elif reprogrammer_mode == "hybrid":
            self.norm = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(nn.Linear(input_dim, d_model), nn.Sigmoid())
            self.local_conv = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=max(1, d_model // 64)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(d_model, d_model, kernel_size=1),
            )
            self.seq_mixer = None
            bottleneck_dim = max(d_model // 4, 128)
            self.bottleneck = nn.Sequential(
                nn.Linear(d_model, bottleneck_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck_dim, d_model),
            )
            self.mlp = None
        elif reprogrammer_mode == "module":
            self.norm = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(nn.Linear(input_dim, d_model), nn.Sigmoid())
            self.bottleneck = None
            self.local_conv = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                batch_first=True,
            )
            self.seq_mixer = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
        else:
            raise ValueError(f"Unknown reprogrammer mode: {reprogrammer_mode}")

    def _mix_primitives(self, primitive_embeds, token_mask=None):
        if self.sequence_mixer is None:
            return primitive_embeds
        if self.adapter_mode == "transformer":
            adapted = self.sequence_mixer(primitive_embeds, src_key_padding_mask=~token_mask)
        elif self.adapter_mode == "mamba":
            adapted = self.sequence_mixer(primitive_embeds, token_mask)
        elif self.adapter_mode == "mlp":
            adapted = primitive_embeds + self.sequence_mixer(primitive_embeds)
        else:
            adapted = self.sequence_mixer(primitive_embeds)
        gate = torch.sigmoid(self.adapter_residual_gate).to(adapted.dtype)
        mixed = primitive_embeds + gate * (adapted - primitive_embeds)
        if token_mask is not None:
            mixed = mixed * token_mask.unsqueeze(-1).to(mixed.dtype)
        return mixed

    def _project_to_llm(self, primitive_embeds, token_mask=None):
        if self.base_proj is None:
            return F.linear(primitive_embeds, self.weight, self.bias)

        base = self.base_proj(primitive_embeds)
        if self.reprogrammer_mode == "mlp":
            return base + self.mlp(self.norm(base))
        if self.reprogrammer_mode == "gated":
            return self.norm(base * self.gate(primitive_embeds))
        if self.reprogrammer_mode == "hybrid":
            gated = base * self.gate(primitive_embeds)
            conv_out = self.local_conv(gated.transpose(1, 2)).transpose(1, 2)
            if token_mask is not None:
                conv_out = conv_out * token_mask.unsqueeze(-1).to(conv_out.dtype)
            return self.norm(base + conv_out + self.bottleneck(gated))
        if self.reprogrammer_mode == "module":
            gated = base * self.gate(primitive_embeds)
            conv_out = self.local_conv(gated.transpose(1, 2)).transpose(1, 2)
            mixed = gated + conv_out
            if token_mask is not None:
                mixed = self.seq_mixer(mixed, src_key_padding_mask=~token_mask)
            else:
                mixed = self.seq_mixer(mixed)
            return self.norm(base + mixed + self.mlp(mixed))
        return base

    def forward(self, primitive_embeds, token_mask=None, task=None):
        mixed = self._mix_primitives(primitive_embeds, token_mask)
        return self._project_to_llm(mixed, token_mask)


# Backward-compatible alias for older imports.
TrajectoryTextReprogrammer = PrimitiveLanguageBridge
