# Multi-Teacher vs. Single-Teacher Knowledge Distillation

An empirical investigation into whether combining soft labels from multiple fine-tuned teachers improves knowledge distillation compared to using a single teacher. We evaluate four fusion strategies across four GLUE benchmark tasks and find that **multi-teacher distillation provides marginal-to-no improvement over the best single teacher** under our experimental conditions.

## Key Finding

> Distillation itself helps — the best distilled student closes ~28% of the teacher–student performance gap compared to training from scratch. However, multi-teacher fusion does not meaningfully outperform the best single-teacher baseline. The average multi-teacher advantage across tasks is **-0.01 percentage points** (effectively zero), with task-level results ranging from +1.1 pp (SST-2) to -0.7 pp (MRPC).

This is a **negative result**, and we believe it is worth reporting. The findings suggest that for standard GLUE tasks with similarly-architected transformer teachers, the diversity of soft labels across teachers may be insufficient to justify the added complexity of multi-teacher fusion.

## Results

### Main Comparison (validation set)

| Method | Type | SST-2 (acc) | MNLI (acc) | QQP (F1) | MRPC (F1) | AVG |
|---|---|---|---|---|---|---|
| Teacher: BERT-large | teacher | 93.00 | 86.63 | 88.10 | 91.62 | 89.84 |
| Teacher: RoBERTa-large | teacher | 95.76 | 90.10 | 85.36 | 92.71 | 90.98 |
| Teacher: DeBERTa-base | teacher | 95.18 | 88.42 | 88.24 | 91.88 | 90.93 |
| Student: no distillation | baseline | 90.60 | 81.80 | 87.07 | 89.17 | 87.16 |
| Distill: BERT-large | single | 91.40 | 82.39 | 87.57 | 89.90 | 87.82 |
| Distill: RoBERTa-large | single | 90.94 | 82.70 | 87.21 | 90.76 | 87.90 |
| Distill: DeBERTa-base | single | 91.28 | 82.67 | 87.87 | 91.12 | **88.24** |
| **Multi: average** | multi | **92.55** | 82.70 | **87.93** | 89.73 | 88.23 |
| Multi: weighted | multi | 91.06 | 82.61 | 87.81 | 90.45 | 87.98 |
| Multi: best-per-sample | multi | 90.94 | 82.40 | 87.72 | 90.14 | 87.80 |
| Multi: learned gating | multi | 91.63 | **82.72** | 87.94 | 89.80 | 88.02 |

### Honest Interpretation

- **Distillation works.** Every distilled student outperforms the no-distillation baseline, confirming that soft label training provides useful signal beyond hard labels alone.
- **Multi-teacher ≈ single-teacher.** The best multi-teacher strategy (average, 88.23 AVG) is statistically indistinguishable from the best single-teacher (DeBERTa-base, 88.24 AVG). The difference is -0.01 pp.
- **No strategy consistently wins.** Simple averaging is the best multi-teacher strategy overall, but it loses to single-teacher DeBERTa on MRPC by 1.4 pp. No fusion method dominates across all tasks.
- **The learned gating network adds complexity without payoff.** Despite having trainable parameters to attend over teachers, it does not outperform the parameter-free average.

### Per-Task Multi-Teacher Advantage (best multi - best single)

| Task | Advantage | Verdict |
|---|---|---|
| SST-2 | +1.15 pp | Modest gain |
| MNLI | +0.02 pp | No difference |
| QQP | +0.07 pp | No difference |
| MRPC | -0.67 pp | Single teacher wins |

## Why Multi-Teacher Didn't Help (Our Hypothesis)

1. **Low teacher diversity.** All three teachers are pretrained transformer encoders (BERT, RoBERTa, DeBERTa) with similar inductive biases. Their soft label distributions may be too correlated for fusion to add signal. Teacher agreement analysis shows they agree on 85-95% of examples depending on the task.
2. **Task saturation.** On well-studied GLUE benchmarks, even DistilBERT reaches ~87-91% accuracy. The remaining error budget may be dominated by genuinely ambiguous examples where no amount of teacher fusion helps.
3. **Averaging washes out signal.** Where teachers disagree, averaging their logits may produce a blurred distribution that is less informative than the single most confident teacher's prediction. Our failure analysis shows that on disagreement examples, multi-teacher students do not meaningfully outperform single-teacher students.

## Architecture

```
Teachers (fine-tuned independently)     Student (distilled)
┌──────────────────────┐
│ BERT-large-uncased   │──┐
└──────────────────────┘  │
┌──────────────────────┐  │  logits    ┌─────────────────────────┐
│ RoBERTa-large        │──┼──────────► │ Fusion Strategy         │
└──────────────────────┘  │            │ (avg / weighted / ...   │──► DistilBERT-base
┌──────────────────────┐  │            │  → fused soft labels)   │    (student)
│ DeBERTa-base         │──┘            └─────────────────────────┘
└──────────────────────┘
```

### Fusion Strategies

| # | Strategy | Description | Learnable? |
|---|----------|-------------|------------|
| 1 | **Average** | Element-wise mean of teacher logits | No |
| 2 | **Weighted average** | Weighted by each teacher's validation performance on the target task | No |
| 3 | **Best-per-sample** | Select the lowest-entropy (most confident) teacher per example | No |
| 4 | **Learned gating** | MLP maps student's [CLS] embedding to per-teacher attention weights | Yes |

### Loss Function

Standard knowledge distillation loss combining soft and hard targets:

```
L = α · KL(softmax(student/T), softmax(teacher_fused/T)) · T² + (1-α) · CE(student, hard_labels)
```

Default hyperparameters: T=6.0, α=0.7 (tuned via grid sweep).

## Project Structure

```
multi_teacher_distill/
├── configs/
│   └── config.py                  # Models, tasks, hyperparameters
├── data/
│   ├── load_data.py               # GLUE data loading + tokenization
│   └── soft_labels/               # Precomputed teacher logits (.npy)
├── teachers/
│   ├── train_teacher.py           # Fine-tune a single teacher
│   └── extract_logits.py          # Extract + save teacher soft labels
├── student/
│   ├── train_student.py           # Baseline student (no distillation)
│   ├── distillation_trainer.py    # Core distillation training loop
│   ├── strategies.py              # 4 fusion strategies + single-teacher passthrough
│   └── checkpoints/               # Saved models + eval_results.json
├── analysis/
│   ├── results_table.py           # Build master results CSV
│   ├── agreement_analysis.py      # Teacher agreement region analysis
│   ├── failure_analysis.py        # Error categorization by cause
│   ├── teacher_confidence.py      # Teacher confidence analysis
│   └── visualizations.py          # Gap analysis, heatmaps, bar charts
├── experiments/
│   ├── configs/sweep_config.py    # Temperature/alpha sweep definitions
│   ├── run_temperature_sweep.py   # Temperature grid search
│   ├── run_alpha_sweep.py         # Alpha grid search
│   ├── run_grid_sweep.py          # Joint T × α grid sweep
│   └── run_full_comparison.py     # Full comparison across seeds
├── results/
│   ├── master_results.csv         # Main results table
│   ├── success_metrics.json       # Aggregated metrics
│   ├── gap_analysis.png           # Teacher–student gap visualization
│   ├── agreement_breakdown.png    # Accuracy by agreement region
│   ├── failure_categories.png     # Error breakdown by cause
│   └── ranking_heatmap.png        # Strategy ranking across tasks
└── src/
    ├── run_all_teachers.py        # Train all 3 teachers × 4 tasks
    ├── run_extract_logits.py      # Extract logits for all teachers
    ├── run_student_baseline.py    # Train student without distillation
    ├── run_single_teacher.py      # Single-teacher distillation baselines
    ├── run_distillation.py        # Multi-teacher distillation (all strategies)
    ├── run_analysis.py            # Run all analysis scripts
    └── verify_logits.py           # Sanity-check saved logits
```

## Reproducing the Experiments

### Requirements

- Python 3.8+
- PyTorch (tested with CUDA)
- Hugging Face `transformers`, `datasets`, `evaluate`
- `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`

```bash
pip install torch transformers datasets evaluate numpy pandas matplotlib seaborn tqdm
```

### Step-by-Step

```bash
# 1. Fine-tune all teachers (3 models × 4 tasks = 12 runs)
python src/run_all_teachers.py

# 2. Extract teacher logits (precompute soft labels for training)
python src/run_extract_logits.py

# 3. Train student baseline (no distillation)
python src/run_student_baseline.py

# 4. Single-teacher distillation baselines
python src/run_single_teacher.py

# 5. Multi-teacher distillation (all 4 fusion strategies × 4 tasks)
python src/run_distillation.py

# 6. Run analysis (results table, agreement analysis, failure analysis, plots)
python src/run_analysis.py
```

### Hyperparameter Sweeps (optional)

```bash
# Temperature sweep (fixed α=0.5)
python experiments/run_temperature_sweep.py

# Alpha sweep (uses best T from temperature sweep)
python experiments/run_alpha_sweep.py

# Joint grid sweep over T × α
python experiments/run_grid_sweep.py
```

### Hardware

All experiments were run on a single GPU. Teacher fine-tuning is the most expensive step (~1-2 hours per teacher-task pair for the large models). Student distillation is fast (~10-20 minutes per configuration) since it trains DistilBERT-base with precomputed logits.

## Analysis Details

### Teacher Agreement Analysis

We split validation examples into three regions based on whether teachers agree:

- **All agree** (~85-95% of examples): All three teachers predict the same class. Student accuracy is high here regardless of distillation method.
- **Partial disagree** (~5-12%): Two teachers agree, one disagrees. This is where multi-teacher fusion could theoretically help by surfacing the majority vote.
- **Full disagree** (~0-3%): All teachers predict different classes (only possible for 3-class MNLI). These are the hardest examples.

**Finding:** Multi-teacher students do not show meaningful accuracy gains over single-teacher students on disagreement examples. The fusion strategies fail to reliably extract signal from teacher disagreements.

### Failure Categorization

Every student error is classified into:
1. **All teachers also wrong** — distillation cannot fix these; the teachers lack the knowledge
2. **At least one teacher was right** — knowledge transfer failed; the student didn't learn from the correct teacher
3. **Error on disagreement** — teachers disagreed and the student picked the wrong side

This breakdown reveals that most student errors fall into category 1 (teachers are also wrong), limiting the ceiling for any distillation improvement.

## Limitations

- **Teacher diversity is low.** All teachers are pretrained transformer encoders. Using architecturally diverse teachers (e.g., CNN, LSTM, or differently pretrained transformers) might yield different conclusions.
- **Single student architecture.** We only test DistilBERT-base. Results may differ for smaller or larger students.
- **GLUE tasks only.** These are well-studied benchmarks where pretrained models already perform well. Multi-teacher distillation may show stronger benefits on harder or lower-resource tasks.
- **No confidence intervals in the main table.** The reported numbers are single-seed runs (seed=42). The experiment infrastructure supports multi-seed evaluation (see `experiments/`), but the main comparison table uses fixed seeds.
- **Offline distillation only.** We precompute teacher logits rather than running teachers at train time. Online distillation with data augmentation or curriculum learning might change the picture.

## What Would Make Multi-Teacher Work Better?

Based on our analysis, future work could explore:

1. **Architecturally diverse teachers** (e.g., mixing transformers with CNNs or retrieval-augmented models) to increase logit diversity
2. **Task-adaptive fusion** — learning different fusion weights per task or per difficulty level
3. **Harder tasks** where single teachers have larger error rates and more room for complementary coverage
4. **Curriculum-based fusion** — weighting teachers differently across training stages

## License

This project is for research and educational purposes.
