# Does Structure Matter?
### An Empirical Study of Data Flow Graphs in Transformers for Decompiled Android Bytecode

An end-to-end vulnerability detection system for Android applications, and a large-scale
empirical study of whether Data Flow Graph augmentation helps code transformers (CodeBERT,
GraphCodeBERT, UniXcoder) on decompiled bytecode.

> 📄 Results, methodology and limitations are reported in the accompanying paper (citation
> will be added on publication). This README describes the repository and deliberately carries
> no result numbers; the raw result files are in `results/`.

---

## Core finding

**We find no consistent evidence that DFG-aware attention helps text-only transformers on
decompiled Android bytecode.** For all three encoder backbones the text-only model has the
slightly higher mean accuracy over three paired seeds, while ROC-AUC is essentially unchanged.
Two of the three paired comparisons are inconclusive, and the third (UniXcoder) is equivalent
to zero within a pre-specified bound. Where the DFG model trades fewer false negatives for more
false positives, the trade is not consistent across seeds, and on GraphCodeBERT the text-only
model reproduces it by moving its decision threshold.

**Not just broken graphs.** Splitting the same test set by source shows the same picture on the
human-written C/C++ from Draper and Devign, where identifiers keep their original names and
almost every function is well-formed: text-only is again slightly ahead for all three
backbones, and no difference is significant. Within LVDAndro, records with balanced and
unbalanced braces show no consistent pattern either.

**What the errors point to.** JADX decompilation replaces identifier names with
machine-generated tokens such as `class_336` and `method_1192`, so the DFG edges connect
placeholders. Functions with such names are missed far more often, by text-only and DFG-aware
models alike. Because the DFG does not help on named C/C++ either, lost names explain the
models' misses but not, on their own, the absence of a DFG benefit. The only named code that is
not near 100% accuracy is C/C++, so this benchmark cannot separate names from language.

## Contributions

1. **End-to-end Android APK pipeline** — DFG extraction from decompiled bytecode at scale.
   The APK path handles Java and Kotlin (native libraries are not analysed); the corpus
   builder handles Java and C.
2. **200k DFG-annotated vulnerability corpus** — balanced across four sources, released as the
   exact corpus the models were trained on, together with a deduplication script
   (`dataset_creation_scripts/make_dedup_dataset.py`) that produces the deduplicated version.
3. **A controlled negative result**: six configurations, three paired seeds each, on one
   duplicate-filtered test set, with equivalence testing, a per-source breakdown, and a
   qualitative analysis of the most confident false negatives.

---

## Pipeline

```mermaid
graph TD
    A[Raw APK File] -->|JADX Decompilation| B(Java/Kotlin Source)
    B -->|Androguard| C{Target Package Filter}
    C -->|Filter| D[3rd Party Libraries]
    C -->|Extract| E[Developer Functions]
    E -->|Tree-Sitter| F(AST)
    F -->|Semantic Analysis| G(DFG)
    E -->|384-token window, truncated| H[Text-only transformer]
    G -.->|stored, not used by the deployed scanner| H
    H -->|GPU Batched Inference| I(Probability Scores)
    I -->|Threshold| J{Classification}
    J -->|Alert| K[Vulnerable]
    J -->|Pass| L[Safe]
```

---

## Layout

| Path | Role |
|---|---|
| corpus (on Kaggle, not in this repo) | the 199,960-entry corpus: [DFG Annotated Compiled Dataset](https://www.kaggle.com/datasets/hasanmahmudabdullah/dfgdataset2) |
| `dataset_creation_scripts/` | raw APK → JSONL pipeline |
| `training_notebooks/re_train/` | the six single-run training notebooks, each carrying its run's outputs |
| `test_scripts/uniform_3seed/`, `test_scripts/canary_uniform_protocol/` | the six notebooks behind the three-seed comparison (one per backbone and arm; each Kaggle version is one seed) |
| `training_notebooks/old_train/` | pre-remediation notebooks — historical, do not run |
| `test_scripts/` | evaluation scripts and the APK scanner pipeline |
| `results/` | result files and figures |
| `results/three_seed/` | the 18 runs of the paper's main comparison (3 backbones × text/DFG × seeds 42, 123, 7): per-sample probabilities, `results.txt` and `results.json` for each |
| `results/meta/` | per-sample labels, source and brace balance of the 18,541 test samples, exported once from the corpus so the per-source analysis runs without it |
| `results/test10_manifest_paper.json`, `results/test10_paper/` | the manifest pairing the 18 runs, and the per-source report built from it |
| `results/test3/`, `results/test3b/` | earlier five-seed GraphCodeBERT experiments (text-only and DFG-aware) |
| `results/superseded/` | runs replaced by later protocols — kept for the record, not used in the paper |
| `APKs/` | the open-source and deliberately vulnerable APKs used for real-world calibration (the commercial StarkVPN APK is not redistributed) |

---

## Reproducing

1. **Environment** — a standard Kaggle GPU environment (P100 or T4).
2. **Dataset** — the corpus is too large for Git and is hosted on Kaggle as
   [DFG Annotated Compiled Dataset](https://www.kaggle.com/datasets/hasanmahmudabdullah/dfgdataset2)
   (`dataset_graphcodebert.jsonl`). On Kaggle, add it as an input and the scripts find it at
   their default `Args.train_file` path; elsewhere, download it and point `Args.train_file` at
   your copy. To build the deduplicated version, run
   `dataset_creation_scripts/make_dedup_dataset.py` on it.
3. **Training** — run any notebook in `training_notebooks/re_train/`. Hyperparameters and the
   split are documented in the paper and set in each notebook's `Args`.
4. **Evaluation** — the scripts in `test_scripts/` cover ROC/PR curves, per-source breakdown,
   TF-IDF baselines, imbalanced deployment simulation, qualitative false-negative extraction,
   and McNemar significance testing. They share the canonical split and duplicate-filter block
   in `test_scripts/split_and_filter.py`.

5. **Checkpoints** — trained model weights are not stored in this repository (they are
   gitignored). The evaluation scripts locate them automatically with the resolver in
   `test_scripts/resolve_checkpoints.py`: attach each training run's output to the Kaggle
   session (*Add Input → Notebooks*), leave the `*_weights` fields blank, and each script prints
   the checkpoint path it resolved. It stops with an error if a checkpoint is missing or
   ambiguous. Outside Kaggle, set the `*_weights` fields to explicit paths.
6. **Statistics without GPUs** — the per-sample predicted probabilities behind the reported
   results are in `results/`, so the paired tests, TOST, McNemar and overlap analyses
   (`aggregate_test3*.py`, `tost_equivalence.py`, `test-8-significance-testing.py`,
   `fn_overlap.py`) can be rerun without retraining. The 18 runs of the main three-seed
   comparison are in `results/three_seed/`. Predictions are thresholded with a strict
   `p > 0.5`, which matches the training notebooks' argmax on exact ties.
7. **Per-source comparison** — compares text-only and DFG-aware runs within each data source,
   from the committed files alone:
   ```bash
   python test_scripts/test-10-per-source-dfg.py --meta results/meta \
       --manifest results/test10_manifest_paper.json --out results/test10_paper
   python test_scripts/test-10-figure.py --json results/test10_paper/test10_per_source_dfg.json \
       --out-gap per_source_dfg.pdf --out-paired per_source_accuracy.pdf
   ```
   `results/meta/` was produced on Kaggle by `test_scripts/test-10-export-metadata.ipynb`,
   which reads the corpus read-only; rerun it only if you change the split.

## Requirements

```bash
pip install -r requirements.txt
```

## License

The code in this repository is released under the [MIT License](LICENSE). The corpus is
derived from LVDAndro, Draper VDISC, Devign and the Juliet Test Suite; its samples remain
subject to the terms of those original datasets (see the Kaggle dataset page). The APKs in
`APKs/` are third-party applications included only for the calibration experiment; they are
not covered by this license and remain the property of their respective owners.
