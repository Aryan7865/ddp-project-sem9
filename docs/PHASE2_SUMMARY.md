# Phase 2 — Custom CNN Optimization (Independent Extension)

## Relationship to Phase 1

**Phase 1** was the original assigned project: a professor-provided 64×64 grayscale, 11-class image dataset, custom CNN development, six controlled experiments, error analysis, model selection, and a single final test evaluation. Phase 1 is **complete and frozen** — see `phase2/PHASE1_PROJECT_RECORD.md` for the full summary and `phase2/PHASE1_FILE_MANIFEST.md` for the exact list of protected artifacts. Nothing in Phase 1 is modified, moved, or deleted by Phase 2 work.

**Phase 2** is an independent extension undertaken after Phase 1's completion, investigating whether the existing custom CNN can be improved further.

## Phase 2 Research Question

> Can systematic optimization of the existing custom CNN improve validation Macro F1 and generalization, without unnecessarily increasing model complexity?

## Metrics

- **Primary:** validation Macro F1
- **Secondary:** accuracy, macro precision/recall, per-class F1 (especially class 1 and class 2), confusion matrix, validation loss, train/validation gap (overfitting), parameter count.
- **Noise floor:** Phase 2 established a measured run-to-run noise band of ±0.02 Macro F1 (std ≈ 0.009, range 0.797–0.817) via a 4-seed diagnostic. Any improvement must exceed this band to be considered real.

## Test Set Rule

The Phase 1 test result (**Accuracy ≈ 73.39%, Macro F1 ≈ 0.6840**) remains the definitive test-set benchmark. Since no Phase 2 model cleared the noise ceiling on the validation set with statistical confidence, re-evaluating on the test set was not warranted. All Phase 2 model development used **training + validation data only**.

## Experiments Conducted

### Learning-Rate Experiments (Exp 7–8)

| Experiment | Change | Macro F1 | Result |
|---|---|---|---|
| Exp 7: ReduceLROnPlateau | Adaptive LR decay (factor=0.5, patience=2) | 0.816 | Within noise band (0.797–0.817); not a real improvement |
| Exp 8: Constant lr=5e-4 | Half the baseline learning rate | 0.801 | Negative — below baseline mean |

See `notebooks/phase2_experiments_7_8.ipynb`.

### Seed Variation Diagnostic (4 seeds: 42, 7, 123, 2024)

Established the noise floor for baseline Model A:

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| Macro F1 | 0.804 | 0.009 | 0.797 | 0.817 |
| Accuracy | 0.886 | 0.005 | 0.879 | 0.891 |
| Class 1 F1 | 0.515 | 0.331 | 0.019 | 0.690 |
| Class 2 F1 | 0.213 | 0.295 | 0.020 | 0.643 |

**Key finding — seed-driven bistability:** depending on the random seed, the model reliably commits to getting either class 1 or class 2 right and the other almost entirely wrong, rather than being consistently wrong in one direction. This also revealed that Exp 7's apparent improvement was within noise.

See `notebooks/phase2_seed_variation_diagnostic.ipynb`.

### Architecture Experiment — Model D (3 seeds each)

**Hypothesis:** an extra 3×3 convolution before the first max-pool preserves boundary detail for the confusable class 1/2 pair.

| Variant | Params | Mean Macro F1 | Std | Result |
|---|---|---|---|---|
| Model D (no L2) | 288,539 | 0.814 | 0.011 | Does not clear noise ceiling |
| Model D + L2(1e-4) | 288,539 | 0.813 | 0.004 | Does not clear noise ceiling |

The per-class analysis showed Model D exhibits the same seed-driven bistability: it flips which of class 1/2 it gets right depending on the seed, rather than resolving the confusion.

See `notebooks/phase2_continuation_execution.ipynb`.

## Conclusion

Across 10 controlled experiments spanning both phases, the original baseline Model A (Macro F1 0.805) has never been beaten with statistical confidence. Phase 2's primary contribution is methodological: the seed variation diagnostic and noise-floor measurement provide a rigorous framework for evaluating any future improvements. The seed-driven bistability finding offers a concrete characterisation of the model's failure mode on the confusable class pair.

## File Structure

- `notebooks/` — all Phase 2 experiment notebooks (fully executed)
- `results/` — experiment logs and seed variation summary (CSV/JSON)
- `figures/` — training curves, confusion matrices, comparison charts
- `*.keras` — trained model checkpoints (Phase 2 only)
- `PHASE1_PROJECT_RECORD.md` — summary of Phase 1 for reference
- `PHASE1_FILE_MANIFEST.md` — list of frozen Phase 1 artifacts

## Status

**Phase 2 complete.** All experiments run, results logged, and conclusions drawn. No Phase 2 model warranted a test-set evaluation — the Phase 1 test result (accuracy 0.734, Macro F1 0.684) remains the final benchmark.
