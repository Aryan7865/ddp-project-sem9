# Speaker Notes for 10-Minute Presentation
## Custom CNN Project — Final Demo

**Total slides:** 15  
**Time allocation:** ~40 seconds per slide  
**Total time:** 10 minutes

---

## General Tips

- **Lead with findings, not metrics:** Say "the model flips which class it confuses" not "class 1 F1 varied from 0.019 to 0.690"
- **Don't apologize for negative results:** Frame them as "we ruled out X" not "X didn't work"
- **Pause for impact:** Let key slides (bistability, experiment results) land before moving on
- **Have backup answers ready:** See COUNTER_QUESTIONS_AND_ANSWERS.md

---

## SLIDE 1 — Title (30 sec)

**Visual:** Project title, your name, sample images

**Say:**
"Good morning. This is my dual-degree project on custom CNN development for 11-class medical image classification. Over the past 2-3 months, I built four custom CNN architectures from scratch, ran 10 controlled experiments, and trained 17 models. The key finding: we discovered seed-driven bistability in confusable class pairs—the model commits to getting one class right or the other based purely on random initialization, and no standard technique could fix this."

**Key point:** Set the scope immediately—4 architectures, 10 experiments, 17 models, 2-3 months. This establishes the work volume upfront.

---

## SLIDE 2 — Problem & Dataset (40 sec)

**Visual:** Dataset stats boxes, class distribution chart

**Say:**
"The professor provided a pre-split dataset of 64-by-64 grayscale medical images across 11 classes. Nearly 14,000 training images, 2,500 validation, 9,000 test. The task: build custom CNN architectures—no pretrained models allowed. The classes are imbalanced, with a 5.6x ratio between the largest and smallest, which is why we chose Macro F1 as our primary metric instead of accuracy. We verified zero duplicates across splits and applied identical preprocessing to all three sets."

**Key point:** Emphasize "custom CNN only" constraint and why Macro F1 matters.

---

## SLIDE 3 — Baseline CNN Architecture (Model A) (45 sec)

**Visual:** Architecture diagram, parameter count

**Say:**
"We started with a deliberately simple baseline—Model A. Three convolutional blocks with increasing filters, 16 to 32 to 64, max-pooling after each, then flatten, dense layer with dropout, and an 11-class softmax. 286,000 parameters. The philosophy was: establish a reliable starting point first, then investigate improvements systematically. This ended up being the strongest architecture across all 10 experiments."

**Key point:** The simplest model won on evidence, not by default.

---

## SLIDE 4 — Baseline Results & The Bottleneck (50 sec)

**Visual:** Result boxes (89% acc, 0.805 F1), confusion matrix, error images

**Say:**
"The baseline achieved 89% accuracy and Macro F1 of 0.805 on validation—strong overall. But here's the bottleneck: 94 out of 95 true class-2 samples were misclassified as class 1. This is the single largest confusion pair in the entire matrix. We analyzed the model's confidence on these errors—about 57 percent, much lower than the 94 percent it shows on correct predictions. So it's genuinely uncertain, not overconfident. Pixel statistics revealed why: classes 1 and 2, which are femur-left and femur-right, have nearly identical mean intensities—185 versus 183, less than 1 percent difference."

**Key point:** This is genuine difficulty, not a bug or labeling error.

---

## SLIDE 5 — Experimental Investigation (35 sec)

**Visual:** Roadmap diagram showing 6 experiments

**Say:**
"Once we found this bottleneck, we didn't guess—we ran six controlled experiments, each changing exactly one thing, to test different hypotheses. Class weighting for the imbalance, augmentation for generalization, a deeper Model B for more capacity, a regularized Model C, and focal loss for hard examples."

**Key point:** Systematic hypothesis testing, not random trial-and-error.

---

## SLIDE 6 — Experiment Results (50 sec)

**Visual:** Results table, bar chart showing Macro F1 across all 6

**Say:**
"Here's the punchline. Every single alternative reduced Macro F1 compared to the baseline. Class weighting dropped it to 0.783—class 2 F1 went to zero, even worse. Augmentation was the worst at 0.776, likely because it disrupted anatomical position cues. Model B, our deeper architecture with 602,000 parameters, overfit—train accuracy 98, validation 89. Model C with regularization was more stable but still below baseline. Focal loss didn't move the needle either. The baseline wasn't selected by default—it won on the evidence."

**Key point:** Negative results are valid findings. We systematically ruled out standard solutions.

---

## SLIDE 7 — What Didn't Work & Why (45 sec)

**Visual:** Bullet list of failures with explanations

**Say:**
"Let me break down why each failed. Class weighting corrects for frequency imbalance, but classes 1 and 2 have almost equal sample counts—the confusion is visual similarity, not frequency. Augmentation likely disrupted positional cues medical images rely on. Model B simply overfit. Model C's regularization helped stability but didn't address the fundamental confusion. And focal loss reweights by confidence, but this problem is structural, not confidence-based. Every mechanistically distinct intervention we tried couldn't fix it."

**Key point:** We understand *why* things failed, not just *that* they failed.

---

## SLIDE 8 — Final Test Evaluation (45 sec)

**Visual:** Val vs test comparison table, test confusion matrix

**Say:**
"We selected Model A based on validation performance and evaluated the test set exactly once—no tuning afterward. The results: validation Macro F1 was 0.805, test dropped to 0.684, a gap of 0.12. We're upfront about that. Two honest hypotheses: comparing six models on one validation set can introduce optimistic bias, or there may be a distributional difference between the validation and test splits. We didn't tune after seeing this because that would defeat the purpose of a held-out test set."

**Key point:** Test-set discipline and honest reporting of the gap.

---

## SLIDE 9 — Learning Rate Experiments (40 sec)

**Visual:** LR experiment table showing Exp 7 and 8

**Say:**
"After the initial six experiments, we investigated learning-rate tuning. Experiment 7 used ReduceLROnPlateau—adaptive learning rate decay. It scored 0.816, which looked like an improvement. Experiment 8, with a constant smaller learning rate, scored 0.801, negative. But before concluding Experiment 7 was a real win, we needed to measure the noise floor."

**Key point:** Don't accept apparent improvements without statistical validation.

---

## SLIDE 10 — The Noise Floor Discovery (60 sec) ⭐ KEY SLIDE

**Visual:** Seed diagnostic chart showing 4 seeds

**Say:**
"We retrained the exact same baseline model with four different random seeds—everything else identical. Macro F1 ranged from 0.797 to 0.817, with a standard deviation of 0.009. Experiment 7's 0.816 was inside this noise band—it wasn't a real improvement, just a lucky seed. But the critical discovery wasn't the noise band itself. Look at the per-class F1s. Seed 42 gets class 1 right with F1 of 0.684 but class 2 wrong at 0.021. Seed 7 flips it—class 2 right at 0.643, class 1 wrong at 0.019. The model doesn't learn to distinguish these two classes. It learns to commit to one or the other based purely on which random initialization it receives. We call this seed-driven bistability."

**Key point:** Pause after "bistability"—this is the most important finding. Let it land.

---

## SLIDE 11 — Model D Architecture Experiment (45 sec)

**Visual:** Hypothesis box, Model D results table

**Say:**
"So we designed one more experiment. Hypothesis: the confusion might be because max-pooling at the full 64-by-64 resolution discards fine boundary detail. Model D adds one extra 3-by-3 convolution before the first pooling layer to preserve that detail. We trained it across three seeds in two variants—with and without L2 regularization. Mean Macro F1: 0.814 for the plain version, 0.813 with L2. Neither clears the noise ceiling of 0.817. And the bistability persists—Model D also flips which class it gets right depending on the seed. Adding a pre-pool convolution didn't resolve the fundamental confusion."

**Key point:** Even a targeted architectural change couldn't escape bistability.

---

## SLIDE 12 — Summary of All Models Built (40 sec)

**Visual:** 4 architecture boxes, model inventory

**Say:**
"Across the full project, we built four custom CNN architectures. Model A, our 286K-parameter baseline, used in 10 of the 17 trained models. Model B, the deeper 602K-parameter version with BatchNorm and global average pooling—overfit. Model C, 251K parameters with L2 regularization—more stable but still below baseline. And Model D, 288K parameters with the extra pre-pool convolution—hypothesis-driven but didn't clear the noise ceiling. Seventeen models total, all logged with confusion matrices and training curves."

**Key point:** Show the breadth of work—4 architectures, 17 trained models.

---

## SLIDE 13 — Where We Got Stuck (40 sec)

**Visual:** Challenge summary with bistability emphasis

**Say:**
"So where did we get stuck? Classes 1 and 2 are visually near-identical—less than 1 percent pixel difference. The bistability problem is the core challenge. Standard techniques—class weighting, augmentation, deeper architectures, regularization, focal loss, learning-rate tuning—none could fix it. This isn't a solvable problem through single-model architectural tweaks. It requires a fundamentally different approach."

**Key point:** Frame this as a characterized challenge, not a failure.

---

## SLIDE 14 — Key Findings (40 sec)

**Visual:** Numbered findings list

**Say:**
"Here are the key findings. One: the simplest model won—Model A outperformed all deeper or regularized alternatives. Two: we identified and characterized the bottleneck through systematic error analysis. Three: we discovered seed-driven bistability and measured a statistical noise floor of plus-or-minus 0.02 Macro F1. Four: we systematically ruled out seven standard techniques and understand why each failed. Five: negative results, honestly reported, are real scientific findings. All 10 experiments are documented with complete metrics."

**Key point:** This is rigorous ML research, not just "I trained some models."

---

## SLIDE 15 — Future Directions (50 sec)

**Visual:** 4 boxes with future work

**Say:**
"So what's next? The highest-impact step is ensembling. We already have four trained models from different seeds. Since they get different classes right, averaging their predictions should recover both—no retraining needed, just 20 lines of code. Second, Grad-CAM visualization to understand what the model looks at. Third, two-stage classification: separate the 11-class problem from a binary specialist for classes 1 versus 2. And fourth, transfer learning with medical ImageNet as a benchmark. These aren't vague ideas—these are concrete, actionable next steps grounded in what we learned."

**Final line:**
"Thank you. I'm happy to answer questions."

---

## Timing Breakdown

| Slide | Time | Cumulative |
|-------|------|-----------|
| 1 | 0:30 | 0:30 |
| 2 | 0:40 | 1:10 |
| 3 | 0:45 | 1:55 |
| 4 | 0:50 | 2:45 |
| 5 | 0:35 | 3:20 |
| 6 | 0:50 | 4:10 |
| 7 | 0:45 | 4:55 |
| 8 | 0:45 | 5:40 |
| 9 | 0:40 | 6:20 |
| 10 | 1:00 | 7:20 |
| 11 | 0:45 | 8:05 |
| 12 | 0:40 | 8:45 |
| 13 | 0:40 | 9:25 |
| 14 | 0:40 | 10:05 |
| 15 | 0:50 | 10:55 |

**Total:** ~11 minutes (leaves 1 minute buffer for unexpected pauses)

---

## Body Language & Delivery Tips

1. **Make eye contact** when stating key findings (bistability, negative results)
2. **Point to the visual** when referencing specific numbers or charts
3. **Slow down** on slides 4, 6, and 10—these are the most important
4. **Don't read the slides**—expand on them with your words
5. **Pause after "bistability"**—give the professor a moment to process
6. **Sound confident about negative results**—they're evidence, not failures

---

## Backup Time Savers

If running over time, compress these sections:

- **Slide 5:** Cut to "We ran six controlled experiments to test different hypotheses" (save 15 sec)
- **Slide 7:** Skip the bullet-by-bullet and say "Each failed for a specific reason—class weighting couldn't fix visual similarity, augmentation disrupted position cues, and so on" (save 20 sec)
- **Slide 12:** Skip model parameter counts, just say "Four architectures, 17 models total" (save 15 sec)

---

## If Asked to Speed Up Mid-Presentation

Say: "I can focus on the key findings and skip some experimental details if you'd like."

Then jump to:
- Slide 4 (bottleneck)
- Slide 6 (all experiments failed)
- Slide 10 (bistability)
- Slide 15 (future work)

---

**Good luck tomorrow. You've got this.**
