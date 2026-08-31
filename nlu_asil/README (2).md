# NLU Robust Experiment — Complete Project Navigation & Handover Guide

> **Purpose of this README:** this is the handover/navigation document for the entire `NLU_Robust_Experiment` folder. It explains what each major folder contains, which files are authoritative, which code belongs to which experiment generation, what has already been run, what can be reproduced, what must be supplied from the local model/audio environment, and where to find the resulting outputs.

This README was prepared by studying the uploaded **ASIL-NLU Colab notebook**, the uploaded code archive, dataset archive, prediction archive, detector archive, results archive, and error-detector experiment archive. The Colab notebook is the source of truth for how the FINAL experiment artifacts were constructed. fileciteturn2file0

---

# 1. What this project is

The project studies robustness of a domain-specific NLU pipeline to **Whisper ASR errors**, especially errors involving domain-specific terminology.

The core idea is:

```text
Audio
  │
  ├──────────────► Whisper encoder representation
  │                         │
  │                         ▼
  │                    Voice-NLU
  │
  └──────────────► Whisper decoder
                            │
                            ▼
                     Text transcript
                            │
                            ▼
                         Text-NLU
```

The Voice-NLU and Text-NLU systems both predict a hierarchy:

```text
Domain
   ↓
Subdomain
   ↓
Topic
   ↓
Document Type
```

The project then asks:

> If Whisper changes a domain-specific word in the transcript, can the disagreement and posterior behaviour of the downstream Voice-NLU and Text-NLU systems reveal that the transcript is suspicious?

The later detector experiments extend this from simple label disagreement to:

- posterior confidence
- entropy
- margin
- cross-model support
- Jensen-Shannon divergence
- Text-NLU posterior displacement
- excess cross-modal change
- hierarchy transitions
- detector ablations
- synthetic-to-real transfer
- feature interpretability
- leakage/sanity audits

A later downstream-reasoning experiment also investigates whether a detector can gate reasoning when **decoder-level corruption is introduced while the Whisper encoder representation remains fixed**.

---

# 2. IMPORTANT: there are multiple generations of artifacts

This folder is the result of merging several Drive/Colab experiment folders. Therefore, you will see names such as:

```text
audio_nlu_models/
text_nlu_models/

models/
models-new/

detector/
detector-new/

audio_embeddings/
embeddings/

error_detector/
error_detector_experiments/
```

These are **not all interchangeable**.

Think of them as three broad generations:

### A. Legacy NLU artifacts

```text
audio_embeddings/
audio_nlu_models/
text_nlu_models/
```

These are used by the older NLU/error-detector scripts in `code/error_detector/`.

### B. FINAL NLU artifacts

```text
embeddings/
models/
```

The uploaded Colab notebook constructs these from the frozen 6000-sample dataset and existing Whisper embeddings.

If your merged folder has a `models-new/` directory, treat it as the newer/handed-over copy of the final model artifacts **only where the consuming code explicitly points to it**.

### C. Error-detector experiment suite

```text
error_detector_experiments/
```

This contains the most complete set of detector experiments and their saved models/results.

### D. Strict detector artifacts

```text
detector-new/
```

This contains the later strict ASR-induced detector retraining artifacts.

**Do not blindly replace `error_detector_experiments/artifacts/models/` with `detector-new/`.** The runtime code currently searches for a specific `real_whisper_detector_B` artifact, whereas `detector-new/` contains several differently named FINAL/STRICT artifacts.

---

# 3. High-level folder map

A normal merged project should look approximately like:

```text
NLU_Robust_Experiment/
│
├── README.md                         ← this document
│
├── audio/                            ← input WAVs: sample_id.wav
│
├── dataset/                          ← datasets and ASR/corruption tables
│
├── audio_embeddings/                 ← legacy Whisper/NLU embeddings
├── embeddings/                       ← FINAL embeddings
│
├── audio_nlu_models/                 ← legacy Voice-NLU models
├── text_nlu_models/                  ← legacy Text-NLU models
├── models/                           ← FINAL NLU models/artifacts
├── models-new/                       ← newer/final model copy, if present
│
├── detector/                         ← FINAL detector artifacts, if present
├── detector-new/                     ← strict/new detector artifacts
├── error_detector/                   ← older detector output directory
├── error_detector_experiments/       ← full detector experiment suite
│
├── predictions/                      ← saved prediction tables
├── results/                          ← FINAL NLU/detector result tables
├── plots/                            ← experiment plots, if present
│
├── code/                             ← source code
│
├── inference/                        ← inference/runtime artifacts, if present
├── environment/                      ← environment specifications
│
├── corrupted_audio_voice_text_diagnostic/
├── acoustic_final_diagnostic/
├── decoder_only_detector_diagnostic/
├── decoder_reasoning_final_600/
│
└── source_artifacts/                 ← copied/archived source material, if present
```

Not every directory above was present in every uploaded ZIP. The names above combine the directory structure created by the Colab notebook with the directories referenced by the uploaded source code.

---

# 4. The most important files to know

If you are taking over the project, these are the files to understand first.

| File/folder | Why it matters |
|---|---|
| `dataset/nlu_robust_6000_scenario_paraphrase_FINAL_70_10_20.csv` | FINAL 6000-sample semantic dataset |
| `dataset/whisper_domain_multitarget_FINAL_REPAIRED_6000.csv` | FINAL repaired real-Whisper dataset |
| `embeddings/` | FINAL 512-D/128-D representations |
| `models/` or `models-new/` | FINAL Voice/Text-NLU artifacts |
| `error_detector_experiments/` | Main detector experiment suite |
| `detector-new/` | Strict detector retraining artifacts |
| `predictions/` | Saved semantic/detector predictions |
| `results/` | FINAL NLU/detector result tables |
| `code/error_detector/feature_extractor.py` | Authoritative detector feature definitions |
| `code/error_detector/run_master_exp.py` | Main detector experiment orchestration |
| `code/error_detector/run_detector_exp.py` | Controlled detector experiment |
| `code/error_detector/run_reasoning_ablation.py` | Decoder-level corruption + downstream reasoning experiment |
| `code/error_detector/decoder_only_detected_diag.py` | Fixed-encoder decoder-only diagnostic |
| `code/voice_nlu_corrupted_embedding/run_acoustic_diagnostic.py` | Acoustic corruption diagnostic |
| `code/voice_nlu_corrupted_embedding/run_acoustic_diag2.py` | Larger acoustic perturbation grid |
| `code/full_runtime/runtime_inference.py` | Single-audio end-to-end detector + reasoning demo |
| `code/verify_migration/verify_deployment.py` | Legacy deployment/hardware sanity check |

---

# 5. DATASET

## 5.1 FINAL semantic dataset

### File

```text
dataset/nlu_robust_6000_scenario_paraphrase_FINAL_70_10_20.csv
```

This is the authoritative FINAL semantic dataset used by the Colab experiment.

It contains:

```text
6000 utterances
600 scenarios
10 paraphrases per scenario
```

Scenario split:

```text
420 train scenarios
 90 validation scenarios
 90 unseen scenarios
```

At utterance level:

```text
4200 train
 900 validation
 900 unseen
```

The critical design property is:

> All 10 paraphrases belonging to one scenario remain in exactly one split.

Therefore, the unseen split contains scenarios that were not observed during training.

### Expected columns

The semantic dataset includes fields such as:

```text
sample_id
scenario_id
split
paraphrase_id
transcript
domain_label
subdomain_label
topic_label
document_type_label
```

---

# 6. DATASET SPLIT RULE

Always respect:

```text
train       → model fitting
validation  → model/threshold selection
unseen      → final generalization evaluation
```

Do **not** randomly reshuffle the 6000 utterances if you are trying to reproduce the experiment.

The scenario-level split is a central part of the experiment.

The dataset README explicitly describes the benchmark as a synthetic controlled benchmark and warns that it is not a guarantee of real-world speech/NLU accuracy.

---

# 7. DOMAIN/TARGET TERM DATASET

### File

```text
dataset/domain_term_targets_6000_multitarget.csv
```

This contains the target terminology used for domain-specific acoustic corruption.

Important fields include:

```text
sample_id
scenario_id
split
transcript
domain_label
subdomain_label
topic_label
document_type_label
target_term
target_source
term_char_start
term_char_end
target_domain
noise_strategy
recommended_noise_type
recommended_snr_db
recommended_corruption_duration
keep_original_audio
target_terms
target_term_count
target_sources
target_selection_logic
```

The target selection is intended to focus corruption on domain-relevant terminology rather than arbitrary words.

---

# 8. CONTROLLED ASR ERROR DATASET

### File

```text
dataset/controlled_asr_error_6000.csv
```

This represents the controlled clean-vs-corrupted transcript experiment.

It is used by:

```text
code/error_detector/run_detector_exp.py
```

The controlled experiment constructs paired observations:

```text
clean/reference transcript → label 0
controlled erroneous transcript → label 1
```

The uploaded detector experiment results contain:

```text
1800 unseen evaluation examples
900 positive
900 negative
```

for the controlled benchmark.

---

# 9. REAL WHISPER DATASET

Several versions exist.

### Older/raw version

```text
dataset/whisper_domain_multitarget_6000.csv
```

The uploaded copy contains:

```text
5946 rows
4158 train
 891 validation
 897 unseen
```

### Repaired FINAL version

```text
dataset/whisper_domain_multitarget_FINAL_REPAIRED_6000.csv
```

This contains the full:

```text
6000 rows
4200 train
 900 validation
 900 unseen
```

The FINAL Colab experiment explicitly repairs **54 missing ASR samples** by adding ground-truth fallback rows and marks them using:

```text
asr_fallback_ground_truth = 1
```

Do not silently treat the old 5946-row file as equivalent to the repaired 6000-row file.

---

# 10. REAL ERROR LABEL DEFINITION

For the real Whisper detector experiments:

```text
real_error_label = (targets_corrupted > 0)
```

Therefore:

```text
1 → at least one tracked domain-specific target term was corrupted
0 → no tracked domain-specific target term was corrupted
```

A normal transcription variation that does not affect a tracked domain target is not automatically treated as a domain-specific error.

This definition is documented in:

```text
error_detector_experiments/results/00_audit/error_definition_report.txt
```

---

# 11. AUDIO

The code expects the audio directory to contain:

```text
audio/
    nlu_0001_01.wav
    nlu_0001_02.wav
    ...
```

The filename is derived directly from:

```text
sample_id + ".wav"
```

For example:

```text
sample_id = nlu_0179_03
```

means:

```text
audio/nlu_0179_03.wav
```

The acoustic diagnostics and reasoning experiments use this convention.

### Important

The uploaded archives did **not** include the full audio directory, so the exact availability of all 6000 WAVs cannot be verified from the supplied ZIPs.

If you move this project to another machine, make sure the audio directory exists and contains the expected WAV files before running audio-based diagnostics.

---

# 12. WHISPER MODEL

The source code expects a local Whisper Base English checkpoint:

```text
/home/spark2/Models/base.en.pt
```

The experiment's manifest identifies the encoder as:

```text
Whisper base.en
```

The encoder representation used for Voice-NLU is:

```text
512 dimensions
```

The FINAL Colab experiment did **not** regenerate the original 512-D embeddings. It explicitly loaded existing precomputed Whisper embeddings.

Therefore:

> If you only want to reproduce the FINAL NLU/detector training from the saved artifacts, do not unnecessarily regenerate the Whisper embedding matrix.

---

# 13. LEGACY VOICE-NLU ARTIFACTS

Directory:

```text
audio_nlu_models/
```

The legacy inference code expects:

```text
audio_nlu_models/
├── whisper_scaler.joblib
├── label_encoders.joblib
├── best_hierarchical_projection.pt
├── domain_mlp.joblib
├── subdomain_mlp.joblib
├── topic_mlp.joblib
└── document_type_mlp.joblib
```

The legacy Voice-NLU path is:

```text
Whisper encoder
    ↓
512-D embedding
    ↓
standard scaler
    ↓
512 → 256 → 128 projection
    ↓
four MLP heads
```

The four heads are:

```text
domain
subdomain
topic
document_type
```

---

# 14. FINAL VOICE-NLU ARTIFACTS

The FINAL Colab notebook creates the newer naming scheme under:

```text
models/
```

Important files are:

```text
voice_whisper_scaler_FINAL_70_10_20.joblib

shared_label_encoders_FINAL_70_10_20.joblib

best_voice_projection_FINAL_70_10_20.pt

voice_domain_label_mlp_FINAL_70_10_20.joblib
voice_subdomain_label_mlp_FINAL_70_10_20.joblib
voice_topic_label_mlp_FINAL_70_10_20.joblib
voice_document_type_label_mlp_FINAL_70_10_20.joblib
```

Architecture:

```text
512
 ↓
256
 ↓
128
 ↓
L2 normalization
 ↓
MLP classifier
```

Projection training in the FINAL Colab run:

```text
loss: hierarchical supervised contrastive loss
temperature: 0.07
batch size: 128
epochs: 50
optimizer: AdamW
learning rate: 1e-3
weight decay: 1e-4
```

The hierarchy weights used by the FINAL notebook are:

```text
domain      0.25
subdomain   0.50
topic       1.00
```

The document-type label is encoded but is not part of the contrastive loss weighting in that training cell.

---

# 15. FINAL TEXT-NLU ARTIFACTS

The Text-NLU path is:

```text
transcript
   ↓
all-MiniLM-L6-v2
   ↓
384-D embedding
   ↓
standard scaler
   ↓
384 → 256 → 128 projection
   ↓
L2 normalization
   ↓
four MLP heads
```

Important FINAL artifacts:

```text
models/
├── all-MiniLM-L6-v2/
├── text_scaler_FINAL_70_10_20.joblib
├── best_text_projection_FINAL_70_10_20.pt
├── text_domain_label_mlp_FINAL_70_10_20.joblib
├── text_subdomain_label_mlp_FINAL_70_10_20.joblib
├── text_topic_label_mlp_FINAL_70_10_20.joblib
├── text_document_type_label_mlp_FINAL_70_10_20.joblib
└── shared_label_encoders_FINAL_70_10_20.joblib
```

The Colab notebook saves a local copy of:

```text
sentence-transformers/all-MiniLM-L6-v2
```

under:

```text
models/all-MiniLM-L6-v2/
```

The external/local model path used by the older code is:

```text
/home/spark2/Models/all-MiniLM-L6-v2
```

---

# 16. FINAL EMBEDDINGS

Directory:

```text
embeddings/
```

The FINAL notebook creates:

```text
whisper_embeddings_FINAL_70_10_20.npy
whisper_embedding_metadata_FINAL_70_10_20.csv

voice_semantic_embeddings_128_FINAL_70_10_20.npy

text_embeddings_384_FINAL_70_10_20.npy

text_semantic_embeddings_128_FINAL_70_10_20.npy
```

Dimensions:

```text
Whisper embeddings             → 6000 × 512
Voice semantic embeddings      → 6000 × 128
Text embeddings                → 6000 × 384
Text semantic embeddings       → 6000 × 128
```

The Whisper embeddings are aligned using:

```text
sample_id
```

not by blindly assuming that row order is identical.

---

# 17. WHY SAMPLE_ID ALIGNMENT MATTERS

The FINAL experiment explicitly builds a lookup:

```text
sample_id → Whisper embedding row
```

and then reconstructs the embedding matrix in dataset order.

This prevents a silent but extremely serious error where:

```text
audio embedding for sample A
```

could accidentally be paired with:

```text
labels/transcript for sample B
```

If you modify the dataset, preserve this alignment logic.

---

# 18. SCALERS

Both Voice-NLU and Text-NLU scalers are fit only on training samples.

Voice:

```text
voice_whisper_scaler_FINAL_70_10_20.joblib
```

Text:

```text
text_scaler_FINAL_70_10_20.joblib
```

Do not refit these scalers on validation or unseen data if reproducing the existing experiment.

---

# 19. NLU RESULTS

Directory:

```text
results/
```

Important files:

```text
VOICE_NLU_HEAD_RESULTS_FINAL_70_10_20.csv
TEXT_NLU_HEAD_RESULTS_FINAL_70_10_20.csv
NLU_COMBINED_HEAD_RESULTS_FINAL_70_10_20.csv
voice_contrastive_training_FINAL_70_10_20.csv
text_contrastive_training_FINAL_70_10_20.csv
```

Reported FINAL NLU results:

### Voice-NLU

| Head | Validation Accuracy | Validation Macro-F1 | Unseen Accuracy | Unseen Macro-F1 |
|---|---:|---:|---:|---:|
| Domain | 0.9900 | 0.9900 | 0.9233 | 0.9194 |
| Subdomain | 0.9211 | 0.9091 | 0.8133 | 0.8023 |
| Topic | 0.8300 | 0.6596 | 0.6011 | 0.3390 |
| Document Type | 0.8689 | 0.7362 | 0.6633 | 0.4551 |

### Text-NLU

| Head | Validation Accuracy | Validation Macro-F1 | Unseen Accuracy | Unseen Macro-F1 |
|---|---:|---:|---:|---:|
| Domain | 0.9956 | 0.9959 | 0.9911 | 0.9838 |
| Subdomain | 0.9811 | 0.9809 | 0.9244 | 0.9220 |
| Topic | 0.8900 | 0.7569 | 0.6678 | 0.5086 |
| Document Type | 0.9144 | 0.8318 | 0.7378 | 0.6565 |

These are **saved results from the supplied experiment artifacts**, not guarantees that a fresh retraining on another machine will produce bit-identical values.

---

# 20. ERROR DETECTOR: CORE IDEA

The detector compares:

```text
Voice-NLU
```

against:

```text
Text-NLU
```

for the same sample.

The Voice-NLU side is derived from the Whisper acoustic encoder representation.

The Text-NLU side is derived from the Whisper decoded transcript.

Conceptually:

```text
same speech
    │
    ├── acoustic path ──► Voice-NLU
    │
    └── decoder text ───► Text-NLU
                              │
                              ▼
                    semantic comparison
                              │
                              ▼
                       error detector
```

This is intended to catch cases where:

```text
audio meaning ≠ decoded transcript meaning
```

---

# 21. AUTHORITATIVE DETECTOR FEATURE CODE

The most important detector source file is:

```text
code/error_detector/feature_extractor.py
```

This should be treated as the authoritative definition of the detector feature families used by the experiment code.

---

# 22. DETECTOR A — HARD DISAGREEMENT

Detector A uses only discrete disagreement information.

Per head:

```text
domain_disagreement
subdomain_disagreement
topic_disagreement
document_type_disagreement
```

and:

```text
total_disagreements
weighted_disagreement
```

Weights:

```text
domain          0.20
subdomain       0.25
topic           0.40
document_type   0.15
```

Detector A is a Logistic Regression pipeline:

```text
StandardScaler
      ↓
LogisticRegression
```

with class balancing.

---

# 23. DETECTOR B — POSTERIOR + EVIDENCE

Detector B extends Detector A with posterior-level evidence.

For each hierarchy head it can use:

```text
Voice top-1 confidence
Text top-1 confidence
Confidence gap
Text probability of Voice label
Voice probability of Text label
Jensen-Shannon divergence
Voice entropy
Text entropy
Voice margin
Text margin
```

Plus aggregate features such as:

```text
mean_voice_confidence
mean_text_confidence
mean_cross_model_support
weighted_js_divergence
strong_conflict_score
```

This is the main detector family used by the runtime.

---

# 24. TEXT POSTERIOR DISPLACEMENT

The later experiment asks a different question:

> How much does the Text-NLU posterior distribution move when clean text becomes corrupted?

The feature extractor calculates, for each head:

```text
label_changed
JS divergence
L1 distance
L2 distance
cosine distance
clean confidence
corrupted confidence
confidence delta
margin delta
entropy delta
probability of clean label
probability of corrupted label
```

Aggregate displacement features include:

```text
disp_mean_js
disp_mean_l1
disp_mean_l2
disp_mean_cosine
disp_weighted_js
```

This is Detector C in the experiment results.

---

# 25. EXCESS CROSS-MODAL FEATURES

The next experiment calculates:

```text
Voice ↔ Corrupted Text
        minus
Voice ↔ Clean Text
```

This isolates the additional semantic disturbance caused by the corruption.

These features are called:

```text
delta_*
```

in the feature tables.

This is Detector D in the experiment results.

---

# 26. HIERARCHICAL TRANSITION FEATURES

The feature extractor also records which semantic levels change between clean and corrupted Text-NLU output.

Examples:

```text
hier_domain_changed
hier_subdomain_changed
hier_topic_changed
hier_document_type_changed

hier_num_changed_levels
hier_first_changed_level
hier_deepest_changed_level
```

These are used by the hierarchy experiment.

---

# 27. ERROR DETECTOR EXPERIMENT SUITE

Directory:

```text
error_detector_experiments/
```

This is the most useful folder for understanding the full detector research progression.

Its structure is:

```text
error_detector_experiments/
│
├── artifacts/
│   ├── voice_nlu/
│   ├── text_nlu/
│   ├── features/
│   └── models/
│
└── results/
    ├── 00_audit/
    ├── 01_controlled_baseline/
    ├── 02_real_whisper_baseline/
    ├── 03_text_posterior_displacement/
    ├── 04_excess_cross_modal/
    ├── 05_combined_detector/
    ├── 06_hierarchy/
    ├── 07_severity/
    ├── 08_domain/
    ├── 10_ablation/
    ├── 11_synthetic_to_real/
    ├── 13_leakage/
    ├── 14_interpretability/
    ├── 15_sanity_check/
    └── FINAL/
```

---

# 28. ERROR DETECTOR ARTIFACTS

## Voice cache

```text
artifacts/voice_nlu/voice_nlu_inference_cache.joblib
```

Contains cached Voice-NLU inference/posterior information.

This exists so the Voice-NLU computation does not have to be repeated when testing multiple text/error datasets.

---

## Text caches

```text
artifacts/text_nlu/
├── controlled_clean_text.joblib
├── controlled_error_text.joblib
├── whisper_clean_text.joblib
└── whisper_corrupted_text.joblib
```

These contain cached Text-NLU results for different transcript sets.

---

## Detector models

```text
artifacts/models/
├── controlled_detector_A.joblib
├── controlled_detector_B.joblib
├── controlled_detector_B_features.json
├── controlled_detector_B_threshold.json
├── real_whisper_detector_B.joblib
├── real_whisper_detector_B_features.json
└── real_whisper_detector_B_threshold.json
```

These are especially important for the existing runtime code.

---

# 29. EXPERIMENT 00 — AUDIT

Directory:

```text
results/00_audit/
```

Files:

```text
dataset_summary.json
error_definition_report.txt
scenario_overlap.csv
```

Open this directory first if you want to verify:

- dataset sizes
- split sizes
- error-label definition
- scenario structure

The supplied audit reports:

```text
Controlled:
6000 samples
4200 / 900 / 900

Real Whisper:
5946 samples in the original real-Whisper file
4158 / 891 / 897
```

The real file was subsequently repaired in the FINAL Colab pipeline to restore 6000 rows.

---

# 30. EXPERIMENT 01 — CONTROLLED BASELINE

Directory:

```text
results/01_controlled_baseline/
```

The unseen evaluation has:

```text
1800 examples
900 positive
900 negative
```

Results:

| Method | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Rule-Based | 0.5007 | 0.6093 | 0.5960 |
| Detector A | 0.6667 | 0.6125 | 0.6030 |
| Detector B | 0.7166 | 0.7575 | 0.7477 |

This is the controlled/synthetic detector baseline.

---

# 31. EXPERIMENT 02 — REAL WHISPER BASELINE

Directory:

```text
results/02_real_whisper_baseline/
```

Evaluation:

```text
897 unseen real-Whisper rows
179 positives
718 negatives
```

The three rows correspond to:

```text
Rule-based
Detector A
Detector B
```

Saved metrics show:

```text
Rule-based:
F1 ≈ 0.1882

Detector A:
F1 ≈ 0.7026
ROC-AUC ≈ 0.9303

Detector B:
F1 = 1.0
ROC-AUC = 1.0
```

Treat the perfect Detector B result as an empirical result of this benchmark, **not as evidence that real-world Whisper error detection is solved**.

---

# 32. EXPERIMENT 03 — TEXT POSTERIOR DISPLACEMENT

Directory:

```text
results/03_text_posterior_displacement/
```

Detector C uses clean→corrupted Text-NLU posterior movement.

Saved unseen result:

```text
Accuracy = 1.0
F1       = 1.0
ROC-AUC  = 1.0
PR-AUC   = 1.0
```

Again, interpret this as a result on the supplied evaluation set.

---

# 33. EXPERIMENT 04 — EXCESS CROSS-MODAL

Directory:

```text
results/04_excess_cross_modal/
```

Detector D uses:

```text
corrupted Voice↔Text features
-
clean Voice↔Text features
```

Reported unseen:

```text
Accuracy ≈ 0.9955
F1       ≈ 0.9889
ROC-AUC  ≈ 0.9981
PR-AUC   ≈ 0.9965
FPR      ≈ 0.00418
```

This is one of the strongest non-combined detector results.

---

# 34. EXPERIMENT 05 — COMBINED DETECTOR

Directory:

```text
results/05_combined_detector/
```

The experiment combines feature families such as:

```text
Detector B
+
posterior displacement
+
excess cross-modal deltas
```

The experiment comparison shows near/perfect unseen performance for the supplied benchmark.

---

# 35. EXPERIMENT 06 — HIERARCHY

Directory:

```text
results/06_hierarchy/
```

This adds hierarchical transition information.

The reported unseen comparison includes a perfect result for:

```text
Detector E + Hierarchy
```

Use the feature definitions and experiment output rather than assuming hierarchy features are independently responsible for all of the performance.

---

# 36. EXPERIMENT 07 — SEVERITY

Directory:

```text
results/07_severity/
```

This studies performance by the number of corrupted target terms.

The supplied result shows:

```text
0 corrupted terms:
    N = 718
    mean detector probability ≈ 0.000356

1 corrupted term:
    N = 175
    recall = 1.0

2+ corrupted terms:
    N = 4
    recall = 1.0
```

This suggests that the detector score strongly separates the corrupted-term cases in this evaluation.

---

# 37. EXPERIMENT 08 — DOMAIN

Directory:

```text
results/08_domain/
```

The supplied domain-specific results contain groups:

```text
medical
legal
finance
general
technology
```

All reported groups have perfect metrics in the supplied table.

Again, this is a property of the saved evaluation result, not a claim of universal domain generalization.

---

# 38. EXPERIMENT 10 — ABLATION

Directory:

```text
results/10_ablation/
```

File:

```text
ablation_comparison.csv
```

The ablation compares:

```text
A1 Hard Disagreement Only
A2 Detector B Posterior
A3 Displacement Only
A4 Excess Cross-Modal Only
A5 Hierarchy Only
A6 Detector B + Displacement
A7 Detector B + Displacement + Delta
A8 All Features Combined
```

This is the file to use when answering:

> "Which feature family contributed to the detector?"

---

# 39. EXPERIMENT 11 — SYNTHETIC TO REAL

Directory:

```text
results/11_synthetic_to_real/
```

This is particularly important scientifically.

A Detector B trained on the controlled/synthetic corruption data performs poorly when directly transferred to the real Whisper corruption set.

Reported:

```text
Accuracy ≈ 0.1550
F1       ≈ 0.2683
ROC-AUC  ≈ 0.0559
PR-AUC   ≈ 0.1091
FPR      = 1.0
```

This is evidence of a strong distribution shift between:

```text
controlled transcript corruption
```

and:

```text
natural/real Whisper corruption
```

Do not remove this experiment just because the result is poor. It is an important negative result.

---

# 40. EXPERIMENT 13 — LEAKAGE AUDIT

Directory:

```text
results/13_leakage/
```

The supplied audit reports:

```text
train/unseen sample overlap = 0
validation/unseen overlap = 0
unseen samples in training = false
threshold tuned on validation only = true
target fields in features = false
```

This is one of the first places to check if someone questions the validity of the detector evaluation.

---

# 41. EXPERIMENT 14 — INTERPRETABILITY

Directory:

```text
results/14_interpretability/
```

Main file:

```text
feature_importance_ranking.csv
```

This contains Logistic Regression feature coefficients and absolute coefficient magnitudes.

The highest-ranked supplied features include posterior/entropy/margin features such as:

```text
document_type_text_entropy
disp_document_type_error_entropy
disp_document_type_error_margin
document_type_text_margin
disp_document_type_p_error_of_error
document_type_text_top1_confidence
subdomain_text_entropy
document_type_confidence_gap
```

Use this file to understand which detector signals the fitted model relied on.

---

# 42. EXPERIMENT 15 — SANITY CHECK

Directory:

```text
results/15_sanity_check/
```

This is an important methodological audit.

It tests variants where redundant/duplicate feature structures are removed.

Files include:

```text
S1_exact_duplicates_removed_model.joblib
S1_exact_duplicates_removed_unseen_predictions.csv

S2_duplicates_and_hierarchy_redundancy_removed_model.joblib
S2_duplicates_and_hierarchy_redundancy_removed_unseen_predictions.csv

S3_continuous_posterior_evidence_only_model.joblib
S3_continuous_posterior_evidence_only_unseen_predictions.csv

sanity_comparison.csv
leakage_audit.json
exact_duplicate_features.csv
sanity_feature_lists.json
```

The supplied sanity comparison reports perfect results for all three tested variants.

This folder is useful when investigating whether the high detector performance is merely caused by duplicated feature information.

---

# 43. FINAL ERROR-DETECTOR RESULTS

Directory:

```text
error_detector_experiments/results/FINAL/
```

Important files:

```text
all_experiments_comparison.csv
best_detector_unseen_predictions.csv
final_scientific_report.md
figures/
```

Figures:

```text
roc_curve_comparison.png
pr_curve_comparison.png
top20_feature_coefficients.png
```

### Read this first

```text
final_scientific_report.md
```

It gives the compact scientific interpretation of the detector experiment suite.

---

# 44. FINAL EXPERIMENT COMPARISON

`all_experiments_comparison.csv` is the best single CSV for comparing detector variants.

It contains columns such as:

```text
experiment
dataset
detector
feature_group
N
positive_count
negative_count
prevalence
threshold
Accuracy
Balanced_Accuracy
Precision
Recall
F1
ROC-AUC
PR-AUC
Specificity
FPR
FNR
TP
TN
FP
FN
Recall_at_FPR_0.05
Recall_at_FPR_0.10
Recall_at_FPR_0.20
```

If someone asks:

> "Which detector performed best?"

Start here.

---

# 45. PREDICTIONS

Directory:

```text
predictions/
```

The supplied archive contains:

```text
hierarchical_train.csv
hierarchical_validation.csv
hierarchical_unseen.csv

ERROR_DETECTOR_UNSEEN_PREDICTIONS_FINAL_70_10_20.csv

VOICE_CLEAN_TEXT_CORRUPTED_TEXT_SEMANTICS_FINAL_70_10_20.csv
```

---

# 46. ERROR DETECTOR UNSEEN PREDICTIONS

File:

```text
predictions/ERROR_DETECTOR_UNSEEN_PREDICTIONS_FINAL_70_10_20.csv
```

Columns:

```text
sample_id
scenario_id
split
branch
error_label
detector_A_probability
detector_B_probability
detector_A_prediction
detector_B_prediction
```

Use this when you want to inspect **individual unseen detector decisions** rather than only aggregate metrics.

---

# 47. VOICE/CLEAN/CORRUPTED SEMANTIC COMPARISON

File:

```text
predictions/VOICE_CLEAN_TEXT_CORRUPTED_TEXT_SEMANTICS_FINAL_70_10_20.csv
```

This is the best file for inspecting:

```text
Voice-NLU prediction
Text-NLU prediction on clean transcript
Text-NLU prediction on corrupted transcript
```

for the same sample.

It contains all four semantic levels:

```text
domain
subdomain
topic
document_type
```

and also includes:

```text
clean_WER
corrupted_WER
domain_term_WER
targets_corrupted
```

This is the file to use when studying an individual corruption → semantic-change chain.

---

# 48. FINAL DETECTOR: ORDINARY VS STRICT LABEL

There are two related target definitions in the supplied FINAL artifacts.

## Standard detector target

```text
targets_corrupted > 0
```

This means:

> a tracked domain-specific target term was corrupted.

The associated threshold configuration is:

```text
detector-new/detector_thresholds_FINAL_70_10_20.json
```

with supplied thresholds:

```text
Rule threshold       = 0.01
Detector A threshold = 0.31
Detector B threshold = 0.64
```

---

## Strict ASR-induced semantic target

The later strict retraining uses:

```text
clean_text_semantically_correct == 1
AND
corrupted_text_semantic_error == 1
```

This is intended to isolate:

> semantic failures caused by the corruption, while requiring the clean text to have been semantically correct first.

Strict thresholds:

```text
Detector A = 0.48
Detector B = 0.55
```

Files:

```text
detector-new/
├── Detector_A_STRICT_ASR_INDUCED.joblib
├── Detector_B_STRICT_ASR_INDUCED.joblib
├── strict_asr_induced_targets.npy
└── strict_detector_thresholds.json
```

---

# 49. IMPORTANT DISTINCTION: DETECTOR B VERSIONS

There are several Detector B artifacts.

### Controlled Detector B

```text
error_detector_experiments/artifacts/models/controlled_detector_B.joblib
```

Trained/evaluated for the controlled corruption setting.

### Real Whisper Detector B

```text
error_detector_experiments/artifacts/models/real_whisper_detector_B.joblib
```

This is the artifact specifically referenced by the current `full_runtime/runtime_inference.py`.

### FINAL strict Detector B

```text
detector-new/Detector_B_STRICT_ASR_INDUCED.joblib
```

This is the later strict target definition.

Do not substitute one for another without understanding the target definition and feature schema used during training.

---

# 50. CODE DIRECTORY

The uploaded code archive contains:

```text
code/
├── requirements.txt
├── sanity_check.log
├── error_detector_classification.log
│
├── verify_migration/
│   ├── voice_nlu_inference.py
│   ├── text_nlu_inference.py
│   └── verify_deployment.py
│
├── error_detector/
│   ├── config.py
│   ├── feature_extractor.py
│   ├── voice_nlu_forward.py
│   ├── text_nlu_forward.py
│   ├── run_detector_exp.py
│   ├── run_master_exp.py
│   ├── run_asr_noise.py
│   ├── dec_stress_controlled_diag.py
│   ├── decoder_only_detected_diag.py
│   └── run_reasoning_ablation.py
│
├── voice_nlu_corrupted_embedding/
│   ├── run_acoustic_diagnostic.py
│   └── run_acoustic_diag2.py
│
└── full_runtime/
    └── runtime_inference.py
```

---

# 51. `requirements.txt`

The supplied code archive specifies:

```text
transformers==4.40.1
sentence-transformers
scikit-learn==1.6.1
numpy==2.1.3
joblib==1.5.3
librosa
soundfile
tqdm
openai-whisper
```

Some later code also imports additional packages for experiments, including:

```text
scipy
matplotlib
bert-score
rouge-score
nltk
```

If a specific diagnostic fails at import time, check the imports at the top of that script rather than assuming the minimal `requirements.txt` covers every later experiment.

---

# 52. `code/error_detector/config.py`

This is the central configuration for the older detector pipeline.

It defines paths for:

```text
dataset
audio embeddings
Voice-NLU models
Text-NLU models
detector outputs
```

The default root is:

```text
/home/spark2/users/intern/Atreyee-Das/NLU_Robust_Experiment
```

If you move the project to another machine, this is one of the first files to edit.

---

# 53. `run_detector_exp.py`

Run this when you specifically want the controlled/paired detector experiment.

Basic usage:

```bash
cd /path/to/NLU_Robust_Experiment/code/error_detector

python run_detector_exp.py
```

Or specify a dataset:

```bash
python run_detector_exp.py \
    --input_csv /path/to/controlled_asr_error_6000.csv
```

The script:

1. Loads the input dataset.
2. Loads/caches Voice-NLU inference.
3. Runs Text-NLU on clean/reference text.
4. Runs Text-NLU on erroneous text.
5. Computes semantic inconsistency.
6. Builds Detector A features.
7. Builds Detector B features.
8. Tunes thresholds on validation.
9. Evaluates on unseen.
10. Saves detector models and thresholds.

---

# 54. `run_master_exp.py`

This is the main experiment orchestrator for the larger detector suite.

It contains stages for:

```text
00 audit
01 controlled baseline
real Whisper suite
15 sanity check
```

It also contains the core machinery used by the later experiment suite.

### IMPORTANT REPRODUCTION WARNING

The supplied `run_master_exp.py` does **not contain the complete implementation of every numbered result directory that exists in the archived results**. In the real-Whisper section, the supplied source contains a comment indicating that portions of the standard experiment block are truncated/bypassed.

Therefore:

> The archived result files under `error_detector_experiments/results/` are the authoritative record of what was previously produced. Do not promise that a fresh execution of the supplied `run_master_exp.py` alone will regenerate every `03`, `04`, `05`, `07`, `08`, `10`, `11`, `13`, and `14` result directory exactly.

This distinction is important for handover.

---

# 55. `feature_extractor.py`

This is the most important reusable detector component.

It defines functions for:

```text
baseline cross-modal features
posterior displacement features
excess cross-modal delta features
hierarchical transition features
```

When writing a new detector experiment, reuse these definitions rather than manually recreating the formulas.

---

# 56. `voice_nlu_forward.py`

Loads:

```text
Voice-NLU label encoders
Voice-NLU MLPs
128-D semantic embeddings
embedding metadata
```

and returns:

```text
sample_id
scenario_id
split
voice_domain
voice_subdomain
voice_topic
voice_document_type
```

plus confidence/posterior information.

The inference is aligned by the stored metadata/sample order.

---

# 57. `text_nlu_forward.py`

Loads:

```text
MiniLM
Text scaler
Text projection
Text label encoders
four Text-NLU MLPs
```

and can run Text-NLU on arbitrary transcript lists.

This is important because the detector does not require Text-NLU to be trained again for every corruption experiment.

---

# 58. `run_asr_noise.py`

This script is related to creating/evaluating ASR corruption under audio noise.

It uses:

```text
Whisper base.en
```

and defines local SNR settings:

```text
6 dB
3 dB
0 dB
```

It writes corrupted audio/JSON/CSV artifacts into an ASR-related output area.

Use this when the experiment requires actual acoustic noise generation rather than transcript-only corruption.

---

# 59. `run_acoustic_diagnostic.py`

Path:

```text
code/voice_nlu_corrupted_embedding/run_acoustic_diagnostic.py
```

This compares Voice-NLU and Text-NLU behaviour under actual corrupted audio.

Its default SNR grid is:

```text
15
12
9
6
3
0 dB
```

It expects:

```text
audio/
audio_nlu_models/
text_nlu_models/
Whisper base.en
MiniLM
```

and writes to:

```text
corrupted_audio_voice_text_diagnostic/
```

Expected output categories include:

```text
audio
embeddings
posterior_npz
results
figures
```

---

# 60. `run_acoustic_diag2.py`

This is the larger perturbation-grid diagnostic.

It uses:

```text
SNR:
30, 27, 24, 21, 18, 15, 12, 9, 6, 3, 0

coverage:
0.25, 0.40, 0.50, 0.70, 1.00

extension:
0, 50, 100, 200 ms
```

The full grid is:

```text
11 × 5 × 4 = 220 conditions per sample
```

Outputs are placed under:

```text
acoustic_final_diagnostic/
```

Important result files include:

```text
results/all_perturbations.csv
results/condition_summary.csv
results/representative_asymmetric_cases.csv
results/final_go_no_go.csv
figures/snr_trends.png
```

It also saves:

```text
posterior_npz/voice_posteriors.npz
posterior_npz/text_posteriors.npz
```

---

# 61. `decoder_only_detected_diag.py`

This is a particularly important diagnostic.

Its purpose is to test:

> Can the existing detector identify decoder-level lexical errors when the Whisper encoder representation is held fixed?

The key methodological property is:

```text
Whisper encoder = fixed
Whisper decoder = perturbed
```

It uses decoder temperatures:

```text
0.0
0.2
0.4
0.6
0.8
```

The script computes the Whisper encoder representation once, then changes the decoder behaviour.

This is useful for separating:

```text
acoustic/encoder corruption
```

from:

```text
decoder-only transcription corruption
```

---

# 62. `run_reasoning_ablation.py`

This is the downstream reasoning experiment.

Its methodology is:

```text
Original audio
    ↓
Whisper encoder
    ↓
fixed encoder representation
    │
    ├── clean decoder
    ├── L1 decoder corruption
    └── L2 decoder corruption
```

The supplied source describes:

```text
L1 bias = 15
L2 bias = 50
```

and uses multi-token logit biasing to favour distractor terms while suppressing target-token IDs.

It then compares reasoning conditions involving:

```text
baseline
ungated Voice-NLU
detector-gated Voice-NLU
```

The experiment writes its outputs to:

```text
decoder_reasoning_final_600/
```

Important output files include:

```text
results/sample_selection.csv
results/reasoning_outputs.csv
results/llm_judge_input.csv
results/invariance.csv / encoder_invariance.csv
results/corruption_metrics.csv
results/detector_metrics.csv
results/reasoning_metrics_per_sample.csv
results/ablation_summary.csv
results/latency_metrics.csv
results/run_summary.json
```

The exact filename should be checked in the generated output because the supplied source has both `invariance_csv` and `encoder_invariance` naming references in different sections.

---

# 63. `full_runtime/runtime_inference.py`

This is the closest thing to a **single-sample end-to-end demonstration**.

It expects one audio file:

```text
TEST_AUDIO_PATH
```

and runs:

```text
Whisper encoder
      ↓
Voice-NLU
      ↓
Whisper decoder
      ↓
Text-NLU
      ↓
Detector B
      ↓
suspicious / normal
      ↓
Gemma reasoning
```

The default test audio is:

```text
audio/nlu_0179_03.wav
```

The code currently expects:

```text
PROJECT_ROOT/models-new/
```

for the FINAL NLU artifacts.

It expects the Detector B artifacts in either:

```text
detector/
```

or:

```text
error_detector_experiments/artifacts/models/
```

Specifically:

```text
real_whisper_detector_B.joblib
real_whisper_detector_B_features.json
real_whisper_detector_B_threshold.json
```

It also expects:

```text
/home/spark2/Models/base.en.pt
/home/spark2/Models/all-MiniLM-L6-v2
/home/spark2/Models/Gemma-4-E4B-it
```

---

# 64. FULL RUNTIME OUTPUT

The runtime prints:

```text
Whisper decoded transcript
```

then for each semantic head:

```text
Voice prediction
Voice confidence
Voice entropy
Voice top-3 distribution

Text prediction
Text confidence
Text entropy
Text top-3 distribution

JS divergence
```

Then:

```text
Detector B probability
Detector threshold
NORMAL / SUSPICIOUS verdict
```

If suspicious, Gemma is prompted to:

```text
1. interpret the literal transcript
2. analyse the Voice-NLU/Text-NLU discrepancy
3. infer the likely intended terminology/request
4. respond to the corrected intent
```

---

# 65. GEMMA MODEL

The full runtime uses:

```text
Gemma-4-E4B-it
```

from:

```text
/home/spark2/Models/Gemma-4-E4B-it
```

The reasoning path is separate from the detector itself.

The detector's role is:

```text
identify whether the transcript is suspicious
```

The Gemma reasoning stage is then conditioned on that verdict.

---

# 66. LEGACY DEPLOYMENT VERIFICATION

Directory:

```text
code/verify_migration/
```

Run:

```bash
cd /path/to/NLU_Robust_Experiment/code/verify_migration

python verify_deployment.py
```

It checks:

```text
PyTorch version
CUDA version
CUDA availability
GPU name
Voice-NLU inference
Whisper decoding
Text-NLU inference
```

It also asserts that both semantic embeddings have shape:

```text
(128,)
```

This script uses the **legacy** artifact directories:

```text
audio_nlu_models/
text_nlu_models/
```

It is therefore not the same as `full_runtime/runtime_inference.py`.

---

# 67. NEW VS LEGACY: WHICH ONE SHOULD I RUN?

## If you want to inspect the old NLU deployment

Use:

```text
code/verify_migration/
```

with:

```text
audio_nlu_models/
text_nlu_models/
```

---

## If you want to inspect the detector research

Use:

```text
error_detector_experiments/
```

and:

```text
code/error_detector/
```

---

## If you want to run a single modern end-to-end sample

Use:

```text
code/full_runtime/runtime_inference.py
```

but first verify:

```text
models-new/
error_detector_experiments/artifacts/models/
Whisper
MiniLM
Gemma
audio/
```

---

## If you want to study acoustic corruption

Use:

```text
code/voice_nlu_corrupted_embedding/
```

---

## If you want decoder-only corruption

Use:

```text
code/error_detector/decoder_only_detected_diag.py
```

---

## If you want downstream reasoning with decoder intervention

Use:

```text
code/error_detector/run_reasoning_ablation.py
```

---

# 68. WHAT NOT TO DO

## Do not overwrite the original datasets

Especially:

```text
nlu_robust_6000_scenario_paraphrase_FINAL_70_10_20.csv
whisper_domain_multitarget_FINAL_REPAIRED_6000.csv
controlled_asr_error_6000.csv
```

Make a copy for a new experiment.

---

## Do not retrain NLU just to run the detector

The detector experiments use the already-trained:

```text
Voice-NLU
Text-NLU
```

models.

The detector itself is trained downstream.

---

## Do not fit scalers on unseen data

The original experiment fits them on training data.

---

## Do not tune the final threshold on unseen

The detector threshold is selected using validation.

Then:

```text
unseen = final test
```

---

## Do not randomly split paraphrases

Keep all paraphrases of a scenario in the same split.

---

## Do not assume transcript WER alone tells you whether the error is clinically/domain relevant

The project specifically tracks domain-specific target corruption.

---

# 69. HOW TO REPRODUCE THE FINAL NLU ARTIFACT BUILD

The uploaded Colab notebook performs this sequence:

```text
1. Mount Google Drive
2. Define source and FINAL experiment roots
3. Create:
   dataset/
   embeddings/
   models/
   detector/
   predictions/
   results/
   plots/
   environment/
   inference/
4. Copy the frozen FINAL semantic dataset
5. Audit scenario leakage
6. Load existing 512-D Whisper embeddings
7. Align embeddings by sample_id
8. Save FINAL 512-D embeddings
9. Fit Voice scaler on train only
10. Save shared label encoders
11. Train Voice hierarchical projection
12. Save best Voice projection
13. Generate 128-D Voice semantic embeddings
14. Train four Voice-NLU MLP heads
15. Load MiniLM
16. Save local MiniLM
17. Generate 384-D Text embeddings
18. Fit Text scaler on train only
19. Train Text projection
20. Generate 128-D Text semantic embeddings
21. Train four Text-NLU MLP heads
22. Save NLU results
23. Build clean/corrupted Text-NLU outputs
24. Construct detector features
25. Train/evaluate detector
26. Save detector artifacts
27. Save predictions and diagnostics
28. Save experiment manifest
29. Save environment information
```

This sequence is the authoritative explanation of the FINAL Colab artifact construction. fileciteturn2file0

---

# 70. HOW TO REPRODUCE THE DETECTOR FROM SAVED NLU ARTIFACTS

The conceptual order is:

```text
FINAL dataset
     ↓
Voice semantic embeddings + Voice-NLU models
     ↓
Voice posteriors
     ↓
clean transcript ─────► Text-NLU
     ↓
corrupted transcript ─► Text-NLU
     ↓
cross-modal features
     ↓
Detector A / Detector B
     ↓
validation threshold
     ↓
unseen evaluation
```

You should **not** retrain Whisper, MiniLM, Voice-NLU or Text-NLU unless you are intentionally creating a new experiment.

---

# 71. HOW TO RUN A NEW SINGLE-SAMPLE DETECTOR CHECK

If all required FINAL artifacts are available, edit:

```text
code/full_runtime/runtime_inference.py
```

and change:

```text
TEST_AUDIO_PATH
```

to:

```text
/path/to/your/audio/sample_id.wav
```

Then verify the model paths:

```text
WHISPER_PATH
MINILM_PATH
GEMMA_PATH
MODELS_DIR
DETECTOR_DIR
EXP_MODELS_DIR
```

Run:

```bash
python code/full_runtime/runtime_inference.py
```

Expected high-level output:

```text
Whisper transcript
↓
Voice-NLU predictions
↓
Text-NLU predictions
↓
posterior comparison
↓
Detector B probability
↓
NORMAL / SUSPICIOUS
↓
Gemma reasoning
```

---

# 72. NEW AUDIO: WHERE TO PUT IT

For a new sample used by the runtime:

```text
audio/
    my_sample.wav
```

Then set:

```python
TEST_AUDIO_PATH = ".../audio/my_sample.wav"
```

For dataset-based experiments, the safer convention is:

```text
audio/<sample_id>.wav
```

because the experiment scripts construct audio paths from `sample_id`.

---

# 73. NEW MODEL: WHERE TO PUT IT

There are two different situations.

## Replacing the base Whisper/MiniLM/Gemma model

The current code expects external local model directories such as:

```text
/home/spark2/Models/base.en.pt
/home/spark2/Models/all-MiniLM-L6-v2
/home/spark2/Models/Gemma-4-E4B-it
```

Change the path constants in the relevant script.

---

## Replacing a trained project artifact

Do not simply rename a model.

The consuming code expects exact filenames such as:

```text
best_voice_projection_FINAL_70_10_20.pt
best_text_projection_FINAL_70_10_20.pt
shared_label_encoders_FINAL_70_10_20.joblib
voice_domain_label_mlp_FINAL_70_10_20.joblib
...
```

For detectors, the feature schema and threshold must correspond to the model.

---

# 74. DETECTOR FEATURE SCHEMA IS PART OF THE MODEL

For a saved detector, preserve all three:

```text
model.joblib
features.json
threshold.json
```

The feature schema tells the runtime exactly which feature columns must be supplied.

Do not use a detector model with a different feature extractor simply because both files are called "Detector B".

---

# 75. ENVIRONMENT ARTIFACTS

The FINAL Colab notebook creates:

```text
environment/
    colab_environment_versions.json
    office_environment.yml
    colab_pip_freeze.txt
```

The supplied `office_environment.yml` specifies:

```text
python=3.11
numpy
pandas
scipy
scikit-learn
joblib
matplotlib
tqdm
```

and pip packages including:

```text
sentence-transformers
transformers
accelerate
safetensors
openai-whisper
```

Use these files as the starting point when moving the project to another workstation.

---

# 76. HARDWARE

The code automatically chooses:

```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

The uploaded migration verification script explicitly reports:

```text
PyTorch version
CUDA version
CUDA availability
GPU name
```

For practical execution of Whisper, MiniLM and Gemma together, a CUDA-capable machine is expected by the existing setup.

The exact external model files are not included in the uploaded ZIPs.

---

# 77. RESEARCH RESULT NAVIGATION

If someone asks:

### "What did the NLU models achieve?"

Open:

```text
results/
├── VOICE_NLU_HEAD_RESULTS_FINAL_70_10_20.csv
├── TEXT_NLU_HEAD_RESULTS_FINAL_70_10_20.csv
└── NLU_COMBINED_HEAD_RESULTS_FINAL_70_10_20.csv
```

### "How good is the detector?"

Open:

```text
error_detector_experiments/results/FINAL/all_experiments_comparison.csv
```

### "What was the best detector?"

Open:

```text
error_detector_experiments/results/FINAL/final_scientific_report.md
```

and:

```text
all_experiments_comparison.csv
```

### "Why does the detector work?"

Open:

```text
results/14_interpretability/feature_importance_ranking.csv
```

and:

```text
results/03_text_posterior_displacement/
results/04_excess_cross_modal/
```

### "Was there leakage?"

Open:

```text
results/13_leakage/leakage_audit.json
results/15_sanity_check/leakage_audit.json
```

### "Does synthetic training transfer to real Whisper errors?"

Open:

```text
results/11_synthetic_to_real/transfer_metrics.csv
```

### "What happens when multiple domain terms are corrupted?"

Open:

```text
results/07_severity/severity_metrics.csv
```

### "Which domains were tested?"

Open:

```text
results/08_domain/domain_metrics.csv
```

### "What happens if the decoder is corrupted but the encoder is fixed?"

Open:

```text
code/error_detector/decoder_only_detected_diag.py
```

and the corresponding:

```text
decoder_only_detector_diagnostic/
```

artifacts.

### "Can detector output be used downstream for reasoning?"

Open:

```text
code/error_detector/run_reasoning_ablation.py
```

and:

```text
decoder_reasoning_final_600/
```

---

# 78. THE MOST IMPORTANT SCIENTIFIC RESULT

The detector experiments support the following experimental observation:

```text
Whisper corruption
       ↓
Text representation changes
       ↓
Text-NLU posterior changes
       ↓
Voice-NLU ↔ Text-NLU inconsistency increases
       ↓
Detector can identify suspicious cases
```

The supplied results also show a major distinction between:

```text
controlled/synthetic corruption
```

and:

```text
real Whisper corruption
```

The synthetic-to-real experiment performs poorly, whereas detectors trained/evaluated using the real Whisper distribution perform much better.

This distribution shift is one of the important conclusions of the experiment suite.

---

# 79. IMPORTANT SCIENTIFIC CAVEAT ABOUT VOICE-NLU

The detector code itself explicitly warns that Voice-NLU is:

> an audio-grounded reference hypothesis, not an independent ground-truth oracle.

Why?

Because Voice-NLU is itself produced by trained models and the acoustic embedding representation used in the comparison is related to the same underlying NLU training pipeline.

Therefore:

```text
Voice-NLU ≠ perfect ground truth
```

Instead:

```text
Voice-NLU = independent-ish acoustic semantic evidence
```

and the detector learns whether:

```text
Text-NLU behaviour
```

looks inconsistent with that evidence.

Do not describe the detector as comparing Text-NLU against a perfect oracle.

---

# 80. CURRENT LIMITATIONS OF THE HANDOVER

Based on the supplied archives, the following should be kept in mind.

## Full audio is not included in the uploaded archives

The code expects:

```text
audio/<sample_id>.wav
```

but the complete audio collection was not supplied in the ZIPs I inspected.

---

## External model checkpoints are not included

The code expects local installations of:

```text
Whisper base.en
all-MiniLM-L6-v2
Gemma
```

The exact paths are hard-coded in several scripts.

---

## Legacy and FINAL artifact names differ

For example:

```text
audio_nlu_models/domain_mlp.joblib
```

is not automatically interchangeable with:

```text
models/voice_domain_label_mlp_FINAL_70_10_20.joblib
```

Use the artifact names expected by the script you are running.

---

## `run_master_exp.py` is not a complete reconstruction of every archived numbered experiment

The result archive contains more experiment stages than the supplied master source fully implements.

Therefore:

```text
archived results = historical experiment record
```

while:

```text
current source code = available reproducible implementation
```

These should not be conflated.

---

# 81. RECOMMENDED HANDOVER WORKFLOW

If a new researcher receives this project tomorrow, tell them to do exactly this:

## Step 1 — Verify the folder

Check:

```text
dataset/
audio/
models-new/ or models/
error_detector_experiments/
predictions/
results/
code/
```

---

## Step 2 — Read the dataset README

```text
dataset/README.txt
```

Understand:

```text
600 scenarios
6000 utterances
420/90/90 scenario split
```

---

## Step 3 — Inspect the FINAL manifest

```text
results/EXPERIMENT_MANIFEST_FINAL_70_10_20.json
```

This records the FINAL experiment configuration.

---

## Step 4 — Verify the NLU models

Use:

```text
results/NLU_COMBINED_HEAD_RESULTS_FINAL_70_10_20.csv
```

---

## Step 5 — Inspect detector summary

Open:

```text
error_detector_experiments/results/FINAL/final_scientific_report.md
```

---

## Step 6 — Inspect the master comparison

Open:

```text
error_detector_experiments/results/FINAL/all_experiments_comparison.csv
```

---

## Step 7 — Inspect leakage/sanity checks

Open:

```text
error_detector_experiments/results/13_leakage/
error_detector_experiments/results/15_sanity_check/
```

---

## Step 8 — Run one inference sample

Use:

```text
code/full_runtime/runtime_inference.py
```

after fixing the local paths.

---

## Step 9 — Only then run new experiments

Do not immediately retrain everything.

Reuse:

```text
Whisper
MiniLM
Voice-NLU
Text-NLU
detector artifacts
```

unless the purpose of the new experiment requires retraining.

---

# 82. ONE-PAGE PIPELINE SUMMARY

The whole project can be understood as four layers.

## Layer 1 — Dataset

```text
6000 utterances
600 scenarios
10 paraphrases/scenario
420/90/90 scenario split
```

↓

## Layer 2 — NLU

```text
Whisper encoder → 512-D → Voice projection → 128-D → Voice-NLU

Whisper transcript → MiniLM 384-D → Text projection → 128-D → Text-NLU
```

↓

## Layer 3 — Error Detector

```text
Voice-NLU
     ↕
Text-NLU

Features:
- hard disagreement
- posterior evidence
- entropy
- margin
- JS divergence
- posterior displacement
- excess cross-modal change
- hierarchy transitions
```

↓

## Layer 4 — Downstream reasoning

```text
Detector
   ↓
normal transcript
      → normal reasoning

suspicious transcript
      → acoustic semantic evidence
      → detector-gated reasoning / intent recovery
```

---

# 83. FINAL FILE-TO-PURPOSE CHEAT SHEET

| If you need to... | Open/run this |
|---|---|
| Understand the dataset | `dataset/README.txt` |
| Inspect FINAL dataset | `dataset/nlu_robust_6000_scenario_paraphrase_FINAL_70_10_20.csv` |
| Inspect domain targets | `dataset/domain_term_targets_6000_multitarget.csv` |
| Inspect real Whisper data | `dataset/whisper_domain_multitarget_FINAL_REPAIRED_6000.csv` |
| Inspect FINAL NLU results | `results/NLU_COMBINED_HEAD_RESULTS_FINAL_70_10_20.csv` |
| Inspect FINAL configuration | `results/EXPERIMENT_MANIFEST_FINAL_70_10_20.json` |
| Inspect Voice-NLU | `models/` or `models-new/` |
| Inspect legacy Voice-NLU | `audio_nlu_models/` |
| Inspect legacy Text-NLU | `text_nlu_models/` |
| Inspect detector architecture | `code/error_detector/feature_extractor.py` |
| Run controlled detector | `code/error_detector/run_detector_exp.py` |
| Run master detector pipeline | `code/error_detector/run_master_exp.py` |
| Inspect all detector results | `error_detector_experiments/results/FINAL/` |
| Compare all experiments | `error_detector_experiments/results/FINAL/all_experiments_comparison.csv` |
| Read scientific conclusion | `error_detector_experiments/results/FINAL/final_scientific_report.md` |
| Inspect individual unseen predictions | `predictions/ERROR_DETECTOR_UNSEEN_PREDICTIONS_FINAL_70_10_20.csv` |
| Inspect Voice vs clean/corrupted Text semantics | `predictions/VOICE_CLEAN_TEXT_CORRUPTED_TEXT_SEMANTICS_FINAL_70_10_20.csv` |
| Check leakage | `error_detector_experiments/results/13_leakage/` |
| Check feature redundancy | `error_detector_experiments/results/15_sanity_check/` |
| Study severity | `error_detector_experiments/results/07_severity/` |
| Study domain behaviour | `error_detector_experiments/results/08_domain/` |
| Study ablations | `error_detector_experiments/results/10_ablation/` |
| Study synthetic→real transfer | `error_detector_experiments/results/11_synthetic_to_real/` |
| Study feature importance | `error_detector_experiments/results/14_interpretability/` |
| Study acoustic corruption | `code/voice_nlu_corrupted_embedding/` |
| Study decoder-only corruption | `code/error_detector/decoder_only_detected_diag.py` |
| Study downstream reasoning | `code/error_detector/run_reasoning_ablation.py` |
| Run one modern end-to-end sample | `code/full_runtime/runtime_inference.py` |
| Verify legacy deployment | `code/verify_migration/verify_deployment.py` |

---

# 84. BEFORE STARTING A NEW EXPERIMENT — CHECKLIST

```text
[ ] Confirm which dataset version is being used.
[ ] Confirm whether it is controlled or real Whisper data.
[ ] Confirm the scenario split is unchanged.
[ ] Confirm audio files are present.
[ ] Confirm Whisper model path.
[ ] Confirm MiniLM model path.
[ ] Confirm Voice-NLU artifact generation.
[ ] Confirm Text-NLU artifact generation.
[ ] Confirm detector model + feature schema + threshold match.
[ ] Record the experiment name/version.
[ ] Do not overwrite old results.
[ ] Save a new CSV/result directory.
[ ] Record the exact threshold selection rule.
[ ] Tune thresholds on validation only.
[ ] Evaluate final performance on unseen only.
[ ] Run leakage checks.
```

---

# 85. FINAL HANDOVER PRINCIPLE

When in doubt, follow this dependency chain:

```text
DATASET
   ↓
EMBEDDINGS
   ↓
NLU MODELS
   ↓
NLU POSTERIORS
   ↓
DETECTOR FEATURES
   ↓
DETECTOR MODEL
   ↓
THRESHOLD
   ↓
PREDICTIONS
   ↓
RESULTS
   ↓
DOWNSTREAM REASONING
```

Do not skip backward in this chain without understanding what artifact the next stage expects.

Most importantly:

> **A detector model is only meaningful together with the feature extractor, feature schema, target definition, threshold-selection procedure, and dataset split used to train it.**

That is why this repository contains multiple Detector B artifacts and multiple generations of model directories. Keep those versions separate and document any new experiment rather than overwriting the existing artifacts.
