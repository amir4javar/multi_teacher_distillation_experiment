# Script: run_all_teachers.py
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"
#os.environ["HF_DATASETS_OFFLINE"] = "1"   # use cached datasets, skip network check
#os.environ["TRANSFORMERS_OFFLINE"] = "1"  # use cached models, skip network check

from configs.config import TEACHERS, TASKS, TRAINING_ARGS
from teachers.train_teacher import train_teacher
from data.load_data import load_glue_task

for task_name in TASKS:
    for teacher_key, model_name in TEACHERS.items():
        print(f"\n{'='*60}")
        print(f"Training {teacher_key} on {task_name}")
        print(f"{'='*60}")

        # Load dataset tokenized for this teacher's specific tokenizer
        print(f"Loading dataset for {teacher_key} on {task_name}...")
        dataset, tokenizer = load_glue_task(
            task_name, model_name, TRAINING_ARGS["teacher"]["max_seq_length"]
        )

        output_dir = f"teachers/checkpoints/{teacher_key}/{task_name}"
        results = train_teacher(
            model_name, task_name, output_dir,
            TRAINING_ARGS["teacher"],
            dataset=dataset, tokenizer=tokenizer,
        )
        print(f"Results: {results}")
