# student/distillation_trainer.py
import os
import sys
import json
import copy
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
import evaluate
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS, TEACHERS, STUDENT_MODEL, TRAINING_ARGS, DISTILL_ARGS, SEED


class DistillationDataset(Dataset):
    """
    Wraps a tokenized HF dataset split with precomputed teacher logits.

    Returns per sample:
      - input_ids, attention_mask from the student tokenizer
      - label (ground truth)
      - teacher_logits: list of tensors, one per teacher, each (num_labels,)
    """

    def __init__(self, hf_dataset_split, teacher_logits_list):
        """
        Args:
            hf_dataset_split: A single split (e.g. dataset["train"]) already
                tokenized with the student tokenizer and set_format("torch").
            teacher_logits_list: List of numpy arrays, one per teacher.
                Each array has shape (num_examples, num_labels).
        """
        self.dataset = hf_dataset_split
        self.teacher_logits = [
            torch.tensor(logits, dtype=torch.float32)
            for logits in teacher_logits_list
        ]
        for i, tl in enumerate(self.teacher_logits):
            assert tl.shape[0] == len(self.dataset), (
                f"Teacher {i} logits length {tl.shape[0]} != "
                f"dataset length {len(self.dataset)}"
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        return {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
            "labels": item["label"],
            "teacher_logits": [tl[idx] for tl in self.teacher_logits],
        }


def distillation_collate_fn(batch):
    """Custom collate that stacks teacher logits into a list of (B, C) tensors."""
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])

    num_teachers = len(batch[0]["teacher_logits"])
    teacher_logits = [
        torch.stack([b["teacher_logits"][t] for b in batch])
        for t in range(num_teachers)
    ]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "teacher_logits": teacher_logits,
    }


def distillation_loss(student_logits, teacher_logits_combined,
                      hard_labels, temperature, alpha):
    """
    Combined distillation + hard-label loss.

    Args:
        student_logits:          (B, C) raw student output
        teacher_logits_combined: (B, C) fused teacher logits
                                 (already merged by the strategy)
        hard_labels:             (B,)   ground-truth class indices
        temperature:             softening temperature
        alpha:                   weight for distillation vs. hard loss

    Returns:
        Scalar loss
    """
    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft_teacher = F.softmax(teacher_logits_combined / temperature, dim=-1)
    kl_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean")
    soft_loss = kl_loss * (temperature ** 2)

    hard_loss = F.cross_entropy(student_logits, hard_labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss


def evaluate_model(model, eval_dataset, task_name, device, batch_size=64):
    """
    Run evaluation on a dataset split.

    Args:
        model: Student model (already on device)
        eval_dataset: Tokenized HF dataset split (set_format("torch"))
        task_name: GLUE task name (for metric selection)
        device: torch device
        batch_size: Eval batch size

    Returns:
        Dict of metric results (e.g. {"accuracy": 0.92})
    """
    metric = evaluate.load("glue", task_name)
    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Evaluating", leave=False, ncols=100):
            inputs = {k: v.to(device) for k, v in batch.items()
                      if k not in ("label", "labels")}
            labels = batch["label"].numpy()
            logits = model(**inputs).logits.cpu().numpy()
            preds = logits.argmax(axis=-1)
            metric.add_batch(predictions=preds, references=labels)

    return metric.compute()


def load_teacher_logits(task_name, split="train", logits_dir="data/soft_labels",
                        teacher_keys=None):
    """
    Load precomputed logits for the specified teachers.

    Args:
        task_name: GLUE task name
        split: "train" or "val"
        logits_dir: Root directory for logit files
        teacher_keys: List of teacher key strings to load.
            Defaults to all teachers in TEACHERS.

    Returns:
        List of numpy arrays, one per teacher.
    """
    if teacher_keys is None:
        teacher_keys = list(TEACHERS.keys())
    suffix = "_logits.npy" if split == "train" else "_val_logits.npy"
    logits_list = []
    for tk in teacher_keys:
        path = os.path.join(logits_dir, task_name, f"{tk}{suffix}")
        logits = np.load(path)
        logits_list.append(logits)
        print(f"  Loaded {tk} {split} logits: {logits.shape}")
    return logits_list


def train_distilled_student(task_name, strategy_fn, strategy_name,
                            config=None, distill_config=None,
                            extra_params=None, needs_hidden_states=False,
                            teacher_keys=None):
    """
    Full training loop for a distilled student.

    Args:
        task_name:           GLUE task name (sst2, mnli, qqp, mrpc)
        strategy_fn:         Callable with signature
                             fn(teacher_logits_list, cls_embedding=None) -> (B, C)
        strategy_name:       String name for logging / checkpoint directory
        config:              Training hyperparams (defaults to TRAINING_ARGS["student"])
        distill_config:      Temperature & alpha  (defaults to DISTILL_ARGS)
        extra_params:        Optional iterable of trainable Parameters for learned
                             strategies (added to optimizer alongside model params)
        needs_hidden_states: If True, extract the [CLS] hidden state from the
                             student and pass it to strategy_fn (required for
                             the learned gating strategy).
        teacher_keys:        List of teacher key strings to load logits for.
                             Defaults to all teachers. Pass a single-element list
                             for single-teacher distillation baselines.

    Returns:
        Dict with evaluation metrics and training metadata
    """
    if config is None:
        config = TRAINING_ARGS["student"]
    if distill_config is None:
        distill_config = DISTILL_ARGS

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Distillation: {strategy_name} / {task_name}")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # --- 1. Load student-tokenized data ---
    from data.load_data import load_glue_task
    dataset, tokenizer = load_glue_task(
        task_name, STUDENT_MODEL, config["max_seq_length"]
    )

    # --- 2. Load teacher logits ---
    print("\nLoading teacher logits...")
    train_logits_list = load_teacher_logits(task_name, split="train",
                                            teacher_keys=teacher_keys)

    # --- 3. Build distillation dataset & loader ---
    train_ds = DistillationDataset(dataset["train"], train_logits_list)
    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=distillation_collate_fn,
    )

    # --- 4. Student model ---
    num_labels = TASKS[task_name]["num_labels"]
    model = AutoModelForSequenceClassification.from_pretrained(
        STUDENT_MODEL, num_labels=num_labels
    ).to(device)

    # --- 5. Optimizer (include strategy's learnable params if any) ---
    params = list(model.parameters())
    if extra_params is not None:
        params += list(extra_params)

    optimizer = torch.optim.AdamW(
        params,
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    total_steps = len(train_loader) * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )

    # --- 6. Training ---
    temperature = distill_config["temperature"]
    alpha = distill_config["alpha"]
    print(f"\n  T={temperature}, alpha={alpha}, epochs={config['epochs']}, "
          f"lr={config['learning_rate']}, batch={config['batch_size']}")
    print(f"  Total steps: {total_steps}, warmup: {warmup_steps}\n")

    use_fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    val_split = "validation_matched" if task_name == "mnli" else "validation"
    metric_name = TASKS[task_name]["metric"]
    best_metric = -1.0
    best_epoch = -1
    best_state = None

    model.train()
    for epoch in range(config["epochs"]):
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader,
                    desc=f"  Epoch {epoch + 1}/{config['epochs']}",
                    leave=True, ncols=100)

        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            teacher_logits = [tl.to(device) for tl in batch["teacher_logits"]]

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids,
                                attention_mask=attention_mask,
                                output_hidden_states=needs_hidden_states)
                student_logits = outputs.logits

                cls_embedding = None
                if needs_hidden_states:
                    cls_embedding = outputs.hidden_states[-1][:, 0, :]

                fused_teacher = strategy_fn(teacher_logits,
                                            cls_embedding=cls_embedding)

                loss = distillation_loss(
                    student_logits, fused_teacher, labels, temperature, alpha
                )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{total_loss / num_batches:.4f}",
                             lr=f"{scheduler.get_last_lr()[0]:.2e}")

        avg_loss = total_loss / num_batches

        # --- Per-epoch validation ---
        val_results = evaluate_model(model, dataset[val_split], task_name, device)
        current_metric = val_results[metric_name]

        improved = current_metric > best_metric
        if improved:
            best_metric = current_metric
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        star = " *" if improved else ""
        print(f"  Epoch {epoch + 1}/{config['epochs']}  "
              f"loss={avg_loss:.4f}  "
              f"{metric_name}={current_metric:.4f}  "
              f"best={best_metric:.4f} (ep {best_epoch}){star}")

        model.train()

    # --- 7. Restore best checkpoint ---
    print(f"\n  Restoring best model from epoch {best_epoch} "
          f"({metric_name}={best_metric:.4f})")
    model.load_state_dict(best_state)

    val_results = evaluate_model(model, dataset[val_split], task_name, device)
    print(f"  Final validation {metric_name}: {val_results[metric_name]:.4f}")

    # --- 8. Save checkpoint + results ---
    save_dir = f"student/checkpoints/{strategy_name}/{task_name}"
    os.makedirs(save_dir, exist_ok=True)

    model.save_pretrained(f"{save_dir}/best_model")
    tokenizer.save_pretrained(f"{save_dir}/best_model")

    results = {
        "task": task_name,
        "strategy": strategy_name,
        "temperature": temperature,
        "alpha": alpha,
        "best_epoch": best_epoch,
        **val_results,
    }
    with open(f"{save_dir}/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {save_dir}/")

    # --- 9. Cleanup ---
    del model, best_state
    torch.cuda.empty_cache()

    return results
