# analysis/utils.py
"""
Shared helpers for the Phase 4 analysis scripts.

Handles two eval_results.json formats:
  - HF Trainer (teachers, baseline): keys like "eval_accuracy", "eval_f1"
  - Distillation trainer (strategies): keys like "accuracy", "f1"
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS, TEACHERS, STUDENT_MODEL, TRAINING_ARGS
from data.load_data import load_glue_task

TASK_LIST = list(TASKS.keys())
TEACHER_KEYS = list(TEACHERS.keys())
MULTI_STRATEGIES = ["average", "weighted", "best_per_sample", "learned"]


def read_metric(results_path, task_name):
    """
    Read the primary metric value from an eval_results.json file.

    Handles both HF Trainer format (eval_accuracy) and
    distillation format (accuracy).

    Returns:
        float metric value, or None if file is missing.
    """
    if not os.path.isfile(results_path):
        return None
    with open(results_path) as f:
        data = json.load(f)
    metric = TASKS[task_name]["metric"]
    for key in [metric, f"eval_{metric}"]:
        if key in data:
            return data[key]
    return None


def get_student_predictions(checkpoint_dir, task_name, batch_size=64):
    """
    Load a saved student model and return (predictions, labels) on
    the validation set.

    Args:
        checkpoint_dir: path containing the saved model
            (e.g. "student/checkpoints/average/sst2/best_model")
        task_name: GLUE task name
        batch_size: inference batch size

    Returns:
        (preds, labels) — both numpy int arrays of shape (num_val,)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset, _ = load_glue_task(
        task_name, STUDENT_MODEL, TRAINING_ARGS["student"]["max_seq_length"]
    )
    val_split = "validation_matched" if task_name == "mnli" else "validation"
    val_ds = dataset[val_split]

    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.to(device).eval()

    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  Predicting {checkpoint_dir}",
                          leave=False, ncols=100):
            inputs = {k: v.to(device) for k, v in batch.items()
                      if k not in ("label", "labels")}
            logits = model(**inputs).logits.cpu().numpy()
            all_preds.append(logits.argmax(axis=-1))
            all_labels.append(batch["label"].numpy())

    del model
    torch.cuda.empty_cache()

    return np.concatenate(all_preds), np.concatenate(all_labels)


def load_teacher_val_predictions(task_name, logits_dir="data/soft_labels"):
    """
    Load teacher validation logits and derive predictions.

    Returns:
        preds_dict: {teacher_key: np.array of int predictions}
        logits_dict: {teacher_key: np.array of shape (N, C)}
    """
    preds_dict, logits_dict = {}, {}
    for tk in TEACHER_KEYS:
        path = os.path.join(logits_dir, task_name, f"{tk}_val_logits.npy")
        logits = np.load(path)
        logits_dict[tk] = logits
        preds_dict[tk] = logits.argmax(axis=-1)
    return preds_dict, logits_dict


def checkpoint_path(strategy_or_type, task_name):
    """
    Return the best_model directory for a given strategy/task.

    Examples:
        checkpoint_path("average", "sst2")
            -> "student/checkpoints/average/sst2/best_model"
        checkpoint_path("baseline", "sst2")
            -> "student/checkpoints/baseline/sst2/best_model"
        checkpoint_path("single_bert-large", "sst2")
            -> "student/checkpoints/single_bert-large/sst2/best_model"
    """
    return f"student/checkpoints/{strategy_or_type}/{task_name}/best_model"


def results_path(strategy_or_type, task_name):
    """Return eval_results.json path for a given strategy/task."""
    return f"student/checkpoints/{strategy_or_type}/{task_name}/eval_results.json"


def teacher_results_path(teacher_key, task_name):
    """Return eval_results.json path for a teacher."""
    return f"teachers/checkpoints/{teacher_key}/{task_name}/eval_results.json"
