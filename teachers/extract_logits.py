# teachers/extract_logits.py
import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS
from data.load_data import load_glue_task


def extract_teacher_logits(teacher_checkpoint, task_name, dataset_split,
                           batch_size=64, desc="Extracting"):
    """
    Run inference on a dataset split and return raw logits.

    Args:
        teacher_checkpoint: Path to fine-tuned teacher
            (e.g. "teachers/checkpoints/bert-large/sst2/best_model")
        task_name: GLUE task name (used only for logging)
        dataset_split: Tokenized HF Dataset split (format already set to "torch")
        batch_size: Inference batch size (can be large — no gradients needed)
        desc: Label shown on the progress bar

    Returns:
        numpy array of shape (num_examples, num_labels)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForSequenceClassification.from_pretrained(teacher_checkpoint)
    model.to(device)
    model.eval()

    dataloader = DataLoader(dataset_split, batch_size=batch_size, shuffle=False)

    all_logits = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc, leave=False):
            inputs = {k: v.to(device) for k, v in batch.items()
                      if k != "label" and k != "labels"}
            outputs = model(**inputs)
            all_logits.append(outputs.logits.cpu().numpy())

    del model
    torch.cuda.empty_cache()

    return np.concatenate(all_logits, axis=0)


def extract_and_save(teacher_key, model_name, task_name, config,
                     output_dir="data/soft_labels", batch_size=64):
    """
    End-to-end: load data with the teacher's own tokenizer, extract
    logits for train + validation splits, and save to disk.

    Each teacher uses a different tokenizer (BERT → WordPiece,
    RoBERTa → BPE, DeBERTa → SentencePiece), so the dataset must be
    re-tokenized per teacher.

    Args:
        teacher_key:  Short name (e.g. "bert-large")
        model_name:   HF model id (e.g. "bert-large-uncased")
        task_name:    GLUE task name
        config:       Training config dict (needs "max_seq_length")
        output_dir:   Root directory for saved logits
        batch_size:   Inference batch size

    Saves:
        {output_dir}/{task_name}/{teacher_key}_logits.npy
        {output_dir}/{task_name}/{teacher_key}_val_logits.npy
    """
    checkpoint = f"teachers/checkpoints/{teacher_key}/{task_name}/best_model"
    if not os.path.isdir(checkpoint):
        print(f"  [SKIP] Checkpoint not found: {checkpoint}")
        return None

    # Tokenize with the teacher's BASE model tokenizer — critical because
    # each teacher family uses a different tokenization scheme.
    dataset, tokenizer = load_glue_task(
        task_name, model_name, config["max_seq_length"]
    )

    save_dir = os.path.join(output_dir, task_name)
    os.makedirs(save_dir, exist_ok=True)

    # --- Train logits ---
    train_split = dataset["train"]
    train_logits = extract_teacher_logits(
        checkpoint, task_name, train_split, batch_size=batch_size,
        desc=f"{teacher_key}/{task_name} train",
    )
    train_path = os.path.join(save_dir, f"{teacher_key}_logits.npy")
    np.save(train_path, train_logits)
    print(f"  Saved {train_logits.shape} -> {train_path}")

    # --- Validation logits (useful for analysis / early stopping later) ---
    val_key = "validation_matched" if task_name == "mnli" else "validation"
    val_split = dataset[val_key]
    val_logits = extract_teacher_logits(
        checkpoint, task_name, val_split, batch_size=batch_size,
        desc=f"{teacher_key}/{task_name} val",
    )
    val_path = os.path.join(save_dir, f"{teacher_key}_val_logits.npy")
    np.save(val_path, val_logits)
    print(f"  Saved {val_logits.shape} -> {val_path}")

    return train_logits.shape
