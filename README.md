# Custom CNNs for 11-Class Medical Image Classification
### Dual Degree Project — Ninth-Semester Submission (2026)

A two-phase academic project building and rigorously evaluating **custom CNN architectures from scratch** (no pretrained backbones) on an 11-class, imbalanced, 64×64 grayscale medical-style image dataset, under the guidance of **Prof. Jayaganthan R, IIT Madras**.

> **Dataset note:** the class structure resembles a known public CT-organ benchmark, but no metadata file confirms this. This project reports only verified, directly-checked properties of the data and does not assert a dataset name as fact.

---

## Group Members & Individual Reports

Each member submitted an individually authored report. Every report covers the same project with a distinct design and a distinct emphasis.

| Member | Roll No. | Report focus | PDF |
|---|---|---|---|
| Aryan Vinod Shirbhate | BS22B009 | Full technical record | [report](reports/Aryan_Shirbhate_BS22B009_DDP_Sem9_Report.pdf) |
| Chirag Goyal | BS22B014 | The 10-experiment journey | [report](reports/Chirag_Goyal_BS22B014_DDP_Sem9_Report.pdf) |
| Anchal Chinchkhede | BS22B044 | Data-centric analysis | [report](reports/Anchal_Chinchkhede_BS22B044_DDP_Sem9_Report.pdf) |
| Harsh Singh | BS22B017 | Architecture & model design | [report](reports/Harsh_Singh_BS22B017_DDP_Sem9_Report.pdf) |
| Harshika Tayade | BS22B043 | Results, evaluation & diagnostics | [report](reports/Harshika_Tayade_BS22B043_DDP_Sem9_Report.pdf) |
| Himanshu Ranjan | *BS22B___* | Challenges, lessons & future work | [report](reports/Himanshu_Ranjan_DDP_Sem9_Report.pdf) |

---

## Headline Results

| | Validation | Test (evaluated once) |
|---|---|---|
| Accuracy | **0.891** | **0.734** |
| Macro F1 | **0.805** | **0.684** |

**Final model: Model A** — a lightweight 3-block custom CNN (286,219 parameters) — selected over five tested alternatives (class-weighted loss, augmentation, a deeper network, a regularized network, focal loss) because it had the highest validation Macro-F1, the least overfitting, and the fewest parameters.

### Phase 2 — optimization & diagnostics

| Experiment | Macro F1 | Result |
|---|---|---|
| Exp 7: ReduceLROnPlateau | 0.816 | Within noise band |
| Exp 8: Constant lr = 5e-4 | 0.801 | Negative |
| Seed diagnostic (4 seeds) | 0.804 ± 0.009 | Established noise floor (0.797–0.817) |
| Model D (3 seeds) | 0.814 ± 0.011 | Does not clear noise ceiling |
| Model D + L2 (3 seeds) | 0.813 ± 0.004 | Does not clear noise ceiling |

**No model beat the baseline with statistical confidence** across either phase.

## Key Finding — Seed-Driven Bistability

Across 10 controlled experiments, the baseline was never beaten with confidence. The project's central discovery is a **seed-driven bistability**: on two visually near-identical classes (1 and 2), the model reliably gets *one* right and the other almost entirely wrong, with the choice determined by random initialization — it never learns to *separate* them. A dedicated multi-seed noise-floor diagnostic established this and debunked a false-positive learning-rate result.

---

## Repository Structure

```
reports/            The six individually authored DDP reports (PDF)
notebooks/
  organ_cnn_project.ipynb     Phase 1 — full pipeline (EDA → 6 experiments → test)
  phase2/                     Phase 2 — LR experiments, seed diagnostic, Model D
docs/               Technical reports, phase summaries, speaker notes, Q&A
results/
  figures/          Phase 1 figures (confusion matrices, curves, error analysis)
  metrics/          Experiment logs (CSV) and final results (JSON)
  phase2_logs/      Phase 2 experiment logs
assets/             Presentation charts, architecture diagrams, sample grids, phase-2 figures
presentation/       Final presentation decks (PPTX)
```

## Reproducing

The dataset (`organsmnist_64.npz`, ~85 MB) and trained checkpoints (`.keras`) are large binaries and are **not** tracked here (see `.gitignore`).

1. Place `organsmnist_64.npz` in the repository root.
2. `pip install tensorflow scikit-learn matplotlib numpy scipy jupyter`
3. Run `notebooks/organ_cnn_project.ipynb` top to bottom for Phase 1 (CPU-only; ~1 hour).
4. Run the Phase 2 notebooks in `notebooks/phase2/`.

---

*Dual Degree Project · Ninth Semester · Guide: Prof. Jayaganthan R, IIT Madras.*
