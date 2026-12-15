"""
Task-specific prompts for trajectory modeling.

Learned embeddings condition the backbone on the requested task.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class TaskPromptEncoder(nn.Module):
    """
    Encode task prompts and readout tokens.

    Prompts can incorporate a trajectory summary.
    Retrieval can reuse prompts learned for another task.
    """

    def __init__(
        self,
        d_model: int = 768,
        max_prompt_len: int = 20,
        use_contextual_prompts: bool = False,
        retrieval_prompt_task: Optional[str] = None,
        use_macro_context_prompt: bool = False,
        macro_context_dim: int = 6,
        macro_prompt_len: int = 2,
    ):
        super().__init__()

        self.d_model = d_model
        self.max_prompt_len = max_prompt_len
        self.use_contextual_prompts = use_contextual_prompts
        self.retrieval_prompt_task = retrieval_prompt_task
        self.use_macro_context_prompt = use_macro_context_prompt
        self.macro_context_dim = macro_context_dim
        self.macro_prompt_len = macro_prompt_len

        # Learned prompt embeddings
        self.task_instructions = nn.ParameterDict({
            'tte': nn.Parameter(torch.randn(10, d_model)),
            'interpolation': nn.Parameter(torch.randn(10, d_model)),
            'search': nn.Parameter(torch.randn(10, d_model)),
            'dp': nn.Parameter(torch.randn(10, d_model)),
            'road_id': nn.Parameter(torch.randn(10, d_model)),
            'time_reg': nn.Parameter(torch.randn(10, d_model)),
        })

        # Readout tokens
        self.task_placeholders = nn.ParameterDict({
            'CLAS': nn.Parameter(torch.randn(1, d_model)),  # classification
            'REG': nn.Parameter(torch.randn(1, d_model))    # regression
        })

        if use_contextual_prompts:
            self.context_to_instruction = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Tanh(),
            )
            self.context_to_placeholder = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Tanh(),
            )
            self.context_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
        else:
            self.context_to_instruction = None
            self.context_to_placeholder = None
            self.context_gate = None

        if use_macro_context_prompt:
            self.macro_prompt_base = nn.Parameter(torch.randn(macro_prompt_len, d_model))
            self.macro_context_proj = nn.Sequential(
                nn.Linear(macro_context_dim, d_model),
                nn.Tanh(),
            )
            self.macro_context_gate = nn.Sequential(
                nn.Linear(macro_context_dim, d_model),
                nn.Sigmoid(),
            )
            self.macro_placeholder_proj = nn.Sequential(
                nn.Linear(macro_context_dim, d_model),
                nn.Tanh(),
            )
        else:
            self.macro_prompt_base = None
            self.macro_context_proj = None
            self.macro_context_gate = None
            self.macro_placeholder_proj = None

    def _resolve_prompt_task(self, task: str) -> str:
        if task in ['search', 'retrieval', 'embedding'] and self.retrieval_prompt_task:
            return self.retrieval_prompt_task
        return task

    def forward(
        self,
        task: str,
        batch_size: int,
        context_summary: Optional[torch.Tensor] = None,
        macro_context: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            task: Task identifier.
            batch_size: Number of trajectories.
            context_summary: Optional trajectory summaries of shape [batch_size, d_model].

        Returns:
            {
                'instruction': [batch_size, inst_len, d_model],
                'placeholder': [batch_size, 1, d_model]
            }
        """
        prompt_task = self._resolve_prompt_task(task)

        # Select the task prompt.
        if prompt_task in self.task_instructions:
            instruction = self.task_instructions[prompt_task]
        else:
            instruction = torch.zeros(10, self.d_model, device=next(self.parameters()).device)

        instruction = instruction.unsqueeze(0).expand(batch_size, -1, -1)

        # Select the readout token.
        if task in ['search', 'retrieval', 'embedding', 'road_id']:
            placeholder_key = 'CLAS'
        else:
            placeholder_key = 'REG'

        placeholder = self.task_placeholders[placeholder_key]
        placeholder = placeholder.unsqueeze(0).expand(batch_size, -1, -1)

        if self.use_contextual_prompts and context_summary is not None:
            instr_delta = self.context_to_instruction(context_summary)
            instr_gate = self.context_gate(context_summary)
            ph_delta = self.context_to_placeholder(context_summary)
            instruction = instruction + (instr_gate.unsqueeze(1) * instr_delta.unsqueeze(1))
            placeholder = placeholder + ph_delta.unsqueeze(1)

        if self.use_macro_context_prompt and macro_context is not None:
            macro_delta = self.macro_context_proj(macro_context)
            macro_gate = self.macro_context_gate(macro_context)
            macro_tokens = self.macro_prompt_base.unsqueeze(0).expand(batch_size, -1, -1)
            macro_tokens = macro_tokens + macro_gate.unsqueeze(1) * macro_delta.unsqueeze(1)
            instruction = torch.cat([macro_tokens, instruction], dim=1)
            placeholder = placeholder + self.macro_placeholder_proj(macro_context).unsqueeze(1)

        return {
            'instruction': instruction,
            'placeholder': placeholder
        }
