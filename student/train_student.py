# student/train_student.py
import torch
import json
from transformers import (AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
import evaluate
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS, STUDENT_MODEL, TRAINING_ARGS
from data.load_data import load_glue_task


def train_student_baseline(task_name, config=None, dataset=None, tokenizer=None):
    """Fine-tune the baseline student model (DistilBERT) on a single GLUE task.

    Args:
        dataset:   Pre-loaded tokenized HuggingFace DatasetDict. If None,
                   load_glue_task is called internally.
        tokenizer: Matching tokenizer. If None, loaded alongside the dataset.
    """

    if config is None:
        config = TRAINING_ARGS["student"]

    model_name = STUDENT_MODEL
    output_dir = f"student/checkpoints/baseline/{task_name}"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load data — use pre-loaded dataset when provided by the runner
    if dataset is None or tokenizer is None:
        dataset, tokenizer = load_glue_task(task_name, model_name,
                                            config["max_seq_length"])

    # 2. Load model
    num_labels = TASKS[task_name]["num_labels"]
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    # 3. Set up evaluation metric
    metric_name = TASKS[task_name]["metric"]
    metric = evaluate.load("glue", task_name)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        return metric.compute(predictions=preds, references=labels)

    # 4. Training arguments — student uses higher LR and more epochs than teacher
    val_split = "validation_matched" if task_name == "mnli" else "validation"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=64,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
        seed=42,
        fp16=True,
        dataloader_num_workers=4,
        report_to="none",
    )

    # 5. Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset[val_split],
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # 6. Save results and model
    eval_results = trainer.evaluate()
    with open(f"{output_dir}/eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    trainer.save_model(f"{output_dir}/best_model")
    tokenizer.save_pretrained(f"{output_dir}/best_model")

    # 7. Free GPU memory
    del model, trainer
    torch.cuda.empty_cache()

    return eval_results
