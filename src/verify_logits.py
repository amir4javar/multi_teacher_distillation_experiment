# Script: verify_logits.py
import os
import sys
import numpy as np
from scipy.special import softmax

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from configs.config import TASKS, TEACHERS

LOGITS_DIR = "data/soft_labels"

all_ok = True

for task_name, task_info in TASKS.items():
    print(f"\n{'='*60}")
    print(f"  {task_name}  (expected num_labels={task_info['num_labels']})")
    print(f"{'='*60}")

    for teacher_key in TEACHERS:
        train_path = os.path.join(LOGITS_DIR, task_name, f"{teacher_key}_logits.npy")
        val_path = os.path.join(LOGITS_DIR, task_name, f"{teacher_key}_val_logits.npy")

        # --- Check file existence ---
        if not os.path.isfile(train_path):
            print(f"  {teacher_key}: [MISSING] {train_path}")
            all_ok = False
            continue

        train_logits = np.load(train_path)
        probs = softmax(train_logits, axis=-1)
        preds = train_logits.argmax(axis=-1)

        print(f"\n  {teacher_key}  (train):")
        print(f"    Shape:          {train_logits.shape}")
        print(f"    Logit range:    [{train_logits.min():.2f}, {train_logits.max():.2f}]")
        print(f"    Mean max prob:  {probs.max(axis=-1).mean():.4f}")
        print(f"    Pred dist:      {dict(zip(*np.unique(preds, return_counts=True)))}")
        print(f"    Example probs[0]: {probs[0]}")

        # Sanity checks
        if train_logits.shape[1] != task_info["num_labels"]:
            print(f"    [FAIL] Expected {task_info['num_labels']} labels, "
                  f"got {train_logits.shape[1]}")
            all_ok = False

        if np.isnan(train_logits).any() or np.isinf(train_logits).any():
            print(f"    [FAIL] Contains NaN or Inf values")
            all_ok = False

        if train_logits.max() > 100 or train_logits.min() < -100:
            print(f"    [WARN] Extreme logit values detected")

        # --- Validation logits (if present) ---
        if os.path.isfile(val_path):
            val_logits = np.load(val_path)
            val_probs = softmax(val_logits, axis=-1)
            print(f"  {teacher_key}  (val):")
            print(f"    Shape:          {val_logits.shape}")
            print(f"    Logit range:    [{val_logits.min():.2f}, {val_logits.max():.2f}]")
            print(f"    Mean max prob:  {val_probs.max(axis=-1).mean():.4f}")

# --- Final verdict ---
print(f"\n{'='*60}")
if all_ok:
    print("All checks passed.")
else:
    print("Some checks FAILED — review output above.")
