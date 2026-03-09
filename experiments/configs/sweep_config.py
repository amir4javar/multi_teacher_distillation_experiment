# experiments/configs/sweep_config.py
"""
Hyperparameter sweep configuration for the empirical investigation.

Experiment 1 — Temperature sweep (fixed alpha = FIXED_ALPHA):
    DeBERTa single-teacher vs. multi-teacher average across T in TEMPERATURES.

Experiment 2 — Alpha sweep (fixed temperature = best from Exp 1):
    Same two configurations across alpha in ALPHAS.

Experiment 3 — Full strategy comparison at optimal (T*, alpha*):
    All 7 configurations (3 single-teacher + 4 multi-teacher) × SEEDS.
"""

# ── Sweep axes ────────────────────────────────────────────────────────────────

TEMPERATURES = [1, 2, 4, 8, 12, 20]
ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
SEEDS = [42, 123, 456]

# ── Fixed hyperparameters ─────────────────────────────────────────────────────

# Alpha held constant while sweeping temperature (Experiment 1)
FIXED_ALPHA = 0.5

# Fallback temperature if Experiment 1 results are not yet available
FIXED_TEMPERATURE = 6.0

# ── Configurations for Experiments 1 & 2 ─────────────────────────────────────
# Best single teacher (DeBERTa-base) vs. multi-teacher average fusion.

SWEEP_CONFIGS = {
    "single_deberta": {
        "type": "single",
        "teacher_key": "deberta-base",
    },
    "multi_average": {
        "type": "multi",
        "strategy": "average",
    },
}

# ── All 7 configurations for Experiment 3 ────────────────────────────────────

ALL_CONFIGS = {
    # Single-teacher baselines
    "single_bert-large": {
        "type": "single",
        "teacher_key": "bert-large",
    },
    "single_roberta-large": {
        "type": "single",
        "teacher_key": "roberta-large",
    },
    "single_deberta-base": {
        "type": "single",
        "teacher_key": "deberta-base",
    },
    # Multi-teacher fusion strategies
    "multi_average": {
        "type": "multi",
        "strategy": "average",
    },
    "multi_learned": {
        "type": "multi",
        "strategy": "learned",
    },
}


#,
#    "multi_weighted": {
#        "type": "multi",
#        "strategy": "weighted",
#    },
#    "multi_best_per_sample": {
#        "type": "multi",
#        "strategy": "best_per_sample",
#    }
