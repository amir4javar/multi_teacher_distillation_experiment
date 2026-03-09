# Script: run_extract_logits.py
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from configs.config import TEACHERS, TASKS, TRAINING_ARGS
from teachers.extract_logits import extract_and_save

teacher_config = TRAINING_ARGS["teacher"]

for task_name in TASKS:
    for teacher_key, model_name in TEACHERS.items():
        print(f"\n{'='*60}")
        print(f"Extracting logits: {teacher_key} on {task_name}")
        print(f"{'='*60}")

        extract_and_save(
            teacher_key, model_name, task_name,
            config=teacher_config, batch_size=64,
        )

print("\nDone — all logits saved under data/soft_labels/")
