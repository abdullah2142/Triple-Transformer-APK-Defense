# Does Structure Matter?
### An Empirical Study of Data Flow Graphs in Transformers for Decompiled Android Bytecode

An end-to-end vulnerability detection system for Android applications, and a large-scale
empirical study of whether Data Flow Graph augmentation helps code transformers (CodeBERT,
GraphCodeBERT, UniXcoder) on decompiled bytecode.

> ## 📄 All results, methodology, decisions and limitations live in **[PAPER.md](PAPER.md)**
>
> This README describes the repository and deliberately carries **no numbers**. Keeping results
> in two places is what let six documents drift apart from each other; there is now exactly one
> source of truth.
>
> **Start at [PAPER.md](PAPER.md) Part 0** — a 30-second summary of what changed and why.
> Part 1 is the live status board and open decisions.

---

## Core finding

**We find no consistent evidence that DFG-aware attention helps text-only transformers on
decompiled Android bytecode.** For all three encoder backbones the text-only model has the
slightly higher mean accuracy over three paired seeds, while ROC-AUC is essentially unchanged.
Two of the three paired comparisons are inconclusive, and the third (UniXcoder) is equivalent
to zero within a pre-specified bound. Where the DFG model trades fewer false negatives for more
false positives, the trade is not consistent across seeds, and on GraphCodeBERT the text-only
model reproduces it by moving its decision threshold.

**Why**: JADX decompilation strips meaningful identifier names, replacing them with
machine-generated tokens such as `class_336` and `method_1192`. The DFG edges still exist, but
they connect semantically empty tokens — the graph is structurally present and informationally
empty.

## Contributions

1. **End-to-end Android APK pipeline** — DFG extraction from decompiled bytecode at scale.
   The APK path handles Java and Kotlin (native libraries are not analysed); the corpus
   builder handles Java and C.
2. **200k DFG-annotated vulnerability corpus** — balanced across four sources, released as the
   exact corpus the models were trained on, together with a deduplication script
   (`dataset_creation_scripts/make_dedup_dataset.py`) that produces the deduplicated version.
3. **Informative negative finding with a mechanistic explanation**, grounded in qualitative
   analysis of the model's most confident false negatives.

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
| **[PAPER.md](PAPER.md)** | **single source of truth** — results, methodology, decisions, limitations |
| corpus (on Kaggle, not in this repo) | the 199,960-entry corpus: [DFG Annotated Compiled Dataset](https://www.kaggle.com/datasets/hasanmahmudabdullah/dfgdataset2) |
| `dataset_creation_scripts/` | raw APK → JSONL pipeline |
| `training_notebooks/re_train/` | the six training notebooks, each carrying its run's outputs |
| `training_notebooks/old_train/` | pre-remediation notebooks — historical, do not run |
| `test_scripts/` | evaluation scripts and the APK scanner pipeline |
| `results/` | result files and figures |
| `APKs/` | the APKs used for real-world calibration |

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
   split are documented in [PAPER.md](PAPER.md) Part 4.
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
   `fn_overlap.py`) can be rerun without retraining.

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
