# configs/config.py

TASKS = {
    "sst2":  {"num_labels": 2, "metric": "accuracy"},
    "mnli":  {"num_labels": 3, "metric": "accuracy"},
    "qqp":   {"num_labels": 2, "metric": "f1"},
    "mrpc":  {"num_labels": 2, "metric": "f1"},
}

TEACHERS = {
    "bert-large":    "bert-large-uncased",
    "roberta-large": "roberta-large",
    "deberta-base":  "microsoft/deberta-base",
}

STUDENT_MODEL = "distilbert-base-uncased"

TRAINING_ARGS = {
    "teacher": {
        "learning_rate": 2e-5,
        "batch_size": 16,        # Reduce to 8 if OOM on BERT-Large
        "epochs": 3,
        "weight_decay": 0.01,
        "warmup_ratio": 0.06,
        "max_seq_length": 128,
    },
    "student": {
        "learning_rate": 5e-5,
        "batch_size": 32,
        "epochs": 5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_seq_length": 128,
    },
}

DISTILL_ARGS = {
    "temperature": 6.0,    # Softens teacher logits; typical range 2-20
    "alpha": 0.7,          # Balance: alpha * distill_loss + (1-alpha) * hard_loss
}

SEED = 42