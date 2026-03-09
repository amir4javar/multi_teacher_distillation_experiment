# data/load_data.py
from datasets import load_dataset
from transformers import AutoTokenizer

def load_glue_task(task_name, model_name, max_length=128):
    """Load and tokenize a GLUE task for a specific model's tokenizer."""
    dataset = load_dataset("glue", task_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Map task names to their text column names
    task_columns = {
        "sst2": ("sentence", None),
        "mnli": ("premise", "hypothesis"),
        "qqp":  ("question1", "question2"),
        "mrpc": ("sentence1", "sentence2"),
    }
    col_a, col_b = task_columns[task_name]

    def tokenize_fn(examples):
        if col_b is None:
            return tokenizer(examples[col_a], truncation=True,
                           max_length=max_length, padding="max_length")
        return tokenizer(examples[col_a], examples[col_b],
                        truncation=True, max_length=max_length,
                        padding="max_length")

    cols_to_remove = [c for c in dataset["train"].column_names if c != "label"]
    tokenized = dataset.map(tokenize_fn, batched=True,
                            remove_columns=cols_to_remove)
    tokenized.set_format("torch")
    return tokenized, tokenizer