# Script: run_student_baseline.py
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"
#os.environ["HF_DATASETS_OFFLINE"] = "1"   # use cached datasets, skip network check
#os.environ["TRANSFORMERS_OFFLINE"] = "1"  # use cached models, skip network check

from configs.config import TASKS, TRAINING_ARGS, STUDENT_MODEL
from student.train_student import train_student_baseline
from data.load_data import load_glue_task

for task_name in TASKS:
    print(f"\n{'='*60}")
    print(f"Training student baseline on {task_name}")
    print(f"{'='*60}")

    # Load dataset tokenized for the student's tokenizer
    print(f"Loading dataset for student on {task_name}...")
    dataset, tokenizer = load_glue_task(
        task_name, STUDENT_MODEL, TRAINING_ARGS["student"]["max_seq_length"]
    )

    results = train_student_baseline(
        task_name, TRAINING_ARGS["student"],
        dataset=dataset, tokenizer=tokenizer,
    )
    print(f"Results: {results}")
