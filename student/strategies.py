# student/strategies.py
"""
Four multi-teacher distillation strategies.

Every strategy is a callable with the signature:

    strategy_fn(teacher_logits_list, cls_embedding=None) -> fused_logits

  - teacher_logits_list : list of (B, C) tensors, one per teacher
  - cls_embedding       : (B, H) CLS hidden state — only used by Strategy 4
  - returns             : (B, C) fused teacher logits

Strategies 1-3 ignore cls_embedding.  Strategy 4 (learned gating)
requires it, which means the training loop must pass
output_hidden_states=True for that strategy.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS, TEACHERS


# ──────────────────────────────────────────────────────────────
# Single-Teacher Baseline (pass-through)
# ──────────────────────────────────────────────────────────────

def single_teacher_strategy(teacher_logits_list, cls_embedding=None):
    """Pass through the lone teacher's logits unchanged."""
    return teacher_logits_list[0]


# ──────────────────────────────────────────────────────────────
# Strategy 1 — Simple Average
# ──────────────────────────────────────────────────────────────

def average_strategy(teacher_logits_list, cls_embedding=None):
    """Element-wise mean of all teacher logits."""
    stacked = torch.stack(teacher_logits_list, dim=0)   # (T, B, C)
    return stacked.mean(dim=0)                           # (B, C)


# ──────────────────────────────────────────────────────────────
# Strategy 2 — Performance-Weighted Average
# ──────────────────────────────────────────────────────────────

def get_teacher_weights(task_name):
    """
    Read each teacher's eval metric and return normalised weights.

    Weights are proportional to the teacher's validation performance
    on the given task (accuracy for sst2/mnli, f1 for qqp/mrpc).
    """
    teacher_keys = list(TEACHERS.keys())
    metric_key = f"eval_{TASKS[task_name]['metric']}"
    scores = []
    for tk in teacher_keys:
        path = f"teachers/checkpoints/{tk}/{task_name}/eval_results.json"
        with open(path) as f:
            results = json.load(f)
        scores.append(results[metric_key])

    total = sum(scores)
    weights = [s / total for s in scores]

    print(f"  Weighted-avg weights for {task_name}: "
          + ", ".join(f"{tk}={w:.4f}" for tk, w in zip(teacher_keys, weights)))
    return weights


def make_weighted_strategy(task_name):
    """Return a strategy closure with fixed per-task weights."""
    weights = get_teacher_weights(task_name)

    def weighted_average_strategy(teacher_logits_list, cls_embedding=None):
        result = torch.zeros_like(teacher_logits_list[0])
        for w, logits in zip(weights, teacher_logits_list):
            result = result + w * logits
        return result

    return weighted_average_strategy


# ──────────────────────────────────────────────────────────────
# Strategy 3 — Best Teacher Per Sample (entropy-based)
# ──────────────────────────────────────────────────────────────

def best_per_sample_strategy(teacher_logits_list, cls_embedding=None):
    """Pick the most confident (lowest-entropy) teacher per sample."""
    stacked = torch.stack(teacher_logits_list, dim=0)       # (T, B, C)

    probs = F.softmax(stacked, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)  # (T, B)

    best_idx = entropy.argmin(dim=0)                         # (B,)

    batch_size = stacked.shape[1]
    batch_range = torch.arange(batch_size, device=stacked.device)
    selected = stacked[best_idx, batch_range, :]             # (B, C)
    return selected


# ──────────────────────────────────────────────────────────────
# Strategy 4 — Learned Gating Network
# ──────────────────────────────────────────────────────────────

class GatingNetwork(nn.Module):
    """
    Small MLP that maps the student's [CLS] embedding to per-teacher
    weights, then produces a weighted combination of teacher logits.

    The gate is trained jointly with the student — gradients from the
    distillation loss flow back through the softmax weights into the
    gate parameters.
    """

    def __init__(self, hidden_size=768, num_teachers=3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_teachers),
        )

    def forward(self, cls_embedding, teacher_logits_list):
        """
        Args:
            cls_embedding:      (B, H) from the student's last hidden layer
            teacher_logits_list: list of T tensors, each (B, C)

        Returns:
            fused_logits: (B, C)
        """
        weights = F.softmax(self.gate(cls_embedding), dim=-1)  # (B, T)
        stacked = torch.stack(teacher_logits_list, dim=1)      # (B, T, C)
        fused = (weights.unsqueeze(-1) * stacked).sum(dim=1)   # (B, C)
        return fused


def make_learned_strategy(device, hidden_size=768, num_teachers=3):
    """
    Instantiate a GatingNetwork and return a (strategy_fn, extra_params)
    tuple that plugs straight into train_distilled_student.

    Args:
        device:       torch device the gate lives on
        hidden_size:  student model hidden size (768 for DistilBERT-base)
        num_teachers: number of teachers

    Returns:
        strategy_fn:  callable(teacher_logits_list, cls_embedding) -> (B, C)
        extra_params: list of Parameters to add to the optimizer
    """
    gate = GatingNetwork(hidden_size, num_teachers).to(device)

    def learned_strategy(teacher_logits_list, cls_embedding=None):
        assert cls_embedding is not None, (
            "Learned gating requires cls_embedding — set "
            "needs_hidden_states=True in train_distilled_student"
        )
        return gate(cls_embedding, teacher_logits_list)

    return learned_strategy, list(gate.parameters())
