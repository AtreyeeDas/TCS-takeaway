# CardioCare AI — Results & Evaluation Navigation Guide

This folder contains the **evaluation results, objective measurements, qualitative assessments, metric definitions, and research/problem documents** for the CardioCare AI speech-assistant experiments.

The purpose of this README is to make the results easy to navigate for someone taking over the project.

> **Important:** The files in this folder are results/documentation files. They are not the source-code entry points for running the two CardioCare pipelines. For running the systems, use the README inside the corresponding source-code project folder.

---

## 1. Start here

If you have just received this folder and want to understand **what was tested and what the results mean**, use this order:

```text
1. Report.odt
      ↓
2. Comparison_Obj_Metrics.ods
      ↓
3. Eval_Pipeline1.ods
      ↓
4. Eval_Pipeline2.ods
      ↓
5. Research Problem Reports*.odt
```

### Why this order?

- **`Report.odt`** gives the easiest overall interpretation of the experiment.
- **`Comparison_Obj_Metrics.ods`** is the main side-by-side objective comparison between Pipeline 1 and Pipeline 2.
- **`Eval_Pipeline1.ods`** contains the detailed Pipeline 1 turn-level results.
- **`Eval_Pipeline2.ods`** contains the detailed Pipeline 2 turn-level results.
- The **Research Problem Reports** documents explain the research problems identified from the experiments and proposed directions for future work. They should not be treated as additional measured benchmark results.

---

# 2. The two systems being compared

The results correspond primarily to two architectures.

## Pipeline 1 — Cascaded

```text
Microphone
    ↓
Silero VAD
    ↓
Whisper Large-v3-Turbo
    ↓
Nemotron-4B-Mini-Hindi
    ↓
Coqui XTTS-v2
    ↓
Speech response
```

This is the modular/cascaded architecture.

Its main strengths observed in the evaluation were:

- lower core processing latency
- lower Time-To-First-Audio
- higher generation throughput
- modularity
- easier debugging and independent component optimization
- stronger deployment/streaming stability

Its major weakness was **acoustic-to-semantic error cascading**: an ASR mistake can enter the LLM context and cause incorrect downstream reasoning.

---

## Pipeline 2 — Native/semi-multimodal

```text
Microphone
    ↓
Silero VAD
    ↓
Gemma Audio Native Core
    ↓
Structured response extraction
    ↓
Coqui XTTS-v2 / other evaluated TTS path
    ↓
Speech response
```

Pipeline 2 attempts to perform speech understanding and reasoning in a unified multimodal model rather than depending on a separate ASR transcript as the main reasoning input.

Its major strengths observed in the evaluation were:

- better transcription quality
- better medical-entity preservation
- stronger handling of pathological/distressed speech
- fewer ASR-to-LLM semantic propagation failures
- substantially better handling of the emergency scenario in the reported evaluation

Its major weakness was **structural/tag-blocking latency during streaming**, which prevented audio output from starting as early as desired.

---

# 3. Main report — `Report.odt`

## Open this first

`Report.odt` is the best document for understanding the final experimental story without going through every spreadsheet row.

It describes:

- the experimental platform
- the two architectures
- the 35-turn evaluation
- the seven conversation groups
- latency findings
- transcription/error findings
- clinical reasoning failures
- emergency handling
- multilingual behaviour
- streaming/tag-blocking behaviour
- recommended next engineering steps

### Evaluation structure

The 35 turns are organized as **7 conversations × 5 turns**:

| Conversation | Focus |
|---|---|
| 1–2 | Everyday cardiovascular questions and medication adherence |
| 3–4 | Blood-pressure concerns and Hindi/Hinglish cardiac escalation |
| 5 | Technical cardiology terminology such as ECG, LVEF and mitral regurgitation |
| 6 | Medical history and medication-related discussion |
| 7 | Acute/emergency escalation |

### Key averages reported in the results

| Metric | Pipeline 1 | Pipeline 2 |
|---|---:|---:|
| Core processing / UPL | ~5.04 s | ~8.62 s |
| TTFA | ~4.67 s | ~8.80 s |
| RTF | ~1.134 | ~1.148 |
| Core generation throughput | ~24.53 tok/s | ~13.73 tok/s |

These numbers are also represented in the objective-result spreadsheets.

The report's broader conclusion is **not that one pipeline wins every category**. Instead:

- Pipeline 1 is faster and more operationally stable.
- Pipeline 2 provides richer speech understanding and avoids some of the cascaded ASR failure modes.
- Pipeline 2's current streaming architecture has a major latency/synchronization problem.

---

# 4. Master comparison workbook — `Comparison_Obj_Metrics.ods`

## This is the main spreadsheet to use for side-by-side comparison.

Open:

```text
Comparison_Obj_Metrics.ods
```

It contains the following sheets:

```text
Comparative Objective Performance
P1 Assessment
P1 metrics definition
P1 components
P2 Assessment
P2 metrics definition
P2 components
```

---

## 4.1 `Comparative Objective Performance`

### Use this sheet when:

You want to answer questions such as:

- Which pipeline is faster?
- Which has lower TTFA?
- How much does Pipeline 2 differ from Pipeline 1 on each turn?
- Which pipeline has the better RTF on a particular turn?
- What are the overall averages?

The sheet contains **35 evaluated turns** followed by an average row.

Important columns include:

- `Conversation No.`
- `ASR_Latency_sec_1`
- `LLM_Latency_sec_1`
- `UPL_sec1`
- `UPL_sec_2`
- `UPL_Diff`
- `Faster_UPL`
- `TTFA_sec_1`
- `TTFA_sec_2`
- `TTFA_Diff`
- `Faster_TTFA`
- Pipeline 1 RTF
- Pipeline 2 RTF
- `Better_RTF`

### Average values in the comparison sheet

The final average row gives approximately:

```text
Pipeline 1 UPL   = 5.0404 s
Pipeline 2 UPL   = 8.6219 s

Pipeline 1 TTFA  = 4.6725 s
Pipeline 2 TTFA  = 8.7988 s

Pipeline 1 RTF   = 1.1344
Pipeline 2 RTF   = 1.1477
```

### How to use this sheet

For a **quick numerical comparison**, start here.

For example:

```text
"How much slower is Pipeline 2's core processing?"
        ↓
Read UPL_sec1 / UPL_sec2 / UPL_Diff

"Which starts audio earlier?"
        ↓
Read TTFA_sec_1 / TTFA_sec_2 / TTFA_Diff

"Which has better RTF for this turn?"
        ↓
Read the two RTF columns and Better_RTF
```

---

# 5. Pipeline 1 detailed results — `Eval_Pipeline1.ods`

Use:

```text
Eval_Pipeline1.ods
```

when you want to investigate **Pipeline 1 itself**, rather than just comparing the two systems.

It contains:

```text
ObjEval_Pipeline1
Metric_Defn
Pipeline Description
```

---

## 5.1 `ObjEval_Pipeline1`

This is the detailed **turn-by-turn evaluation table**.

Each row corresponds to one conversational turn.

The table contains information including:

- conversation/turn number
- original script
- timestamp
- Whisper transcript
- generated response
- response language
- transcription/response quality assessment
- empathy/human-likeness assessment
- clinical appropriateness assessment
- latency measurements
- token counts
- throughput
- RTF
- WER
- CER

### Use this sheet to investigate an individual failure

For example, if someone asks:

> "Where did Pipeline 1 fail on the cardiology terminology test?"

Look at the rows corresponding to:

```text
5.1
5.2
5.3
5.4
5.5
```

The report specifically discusses failures involving terminology such as:

- ECG
- atrial fibrillation
- mitral valve regurgitation
- other cardiology-specific terms

For the emergency behaviour, inspect:

```text
7.1
7.2
7.3
7.4
7.5
```

Turn **7.5** is particularly important because it is the pulmonary-edema/emergency scenario discussed in the report.

---

## 5.2 `Metric_Defn`

This sheet explains what Pipeline 1's numerical columns mean.

Examples include:

- `ASR_Latency_sec`
- `LLM_Latency_sec`
- `TTS_Total_Time_sec`
- `TTFA_sec`
- `E2E_Latency_sec`
- audio/token volume measures
- `LLM_TPS`
- `TTS_CPS`
- `RTF`
- `CMTT`
- ASR audio-token rate

### If a number looks unfamiliar

Do **not** guess what the column means.

Open `Metric_Defn` first.

---

## 5.3 `Pipeline Description`

This sheet documents the Pipeline 1 components and their reported resource information.

The listed stack includes:

| Component | Model |
|---|---|
| Mic/Speaker | AB 13X USB Audio |
| VAD | Silero VAD |
| ASR | Whisper Large-v3-Turbo |
| Reasoning | Nemotron-4-Mini-Hindi-4B-Instruct |
| TTS | Coqui XTTS-v2 |

The sheet also contains reported model size and approximate VRAM information.

---

# 6. Pipeline 2 detailed results — `Eval_Pipeline2.ods`

Use:

```text
Eval_Pipeline2.ods
```

when investigating Pipeline 2 in detail.

Its sheets are:

```text
ObjEval_Pipeline2
Metric_Defn
Pipeline Description
```

---

## 6.1 `ObjEval_Pipeline2`

This is the Pipeline 2 turn-level evaluation table.

Important fields include:

- conversation number
- original script
- timestamp
- generated/decoded transcript
- response
- response language
- transcription + response quality
- empathy/human-likeness
- clinical appropriateness
- `UPL_sec`
- `TTFA_sec`
- `TTS_Total_Time_sec`
- `E2E_Latency_sec`
- audio/text/response token counts
- `Gemma_Core_TPS`
- audio ingestion rate
- `TTS_CPS`
- `RTF`
- `CMTT`
- `Turn_WER`
- `Turn_CER`

### Important turns

For clinical/error analysis, pay particular attention to:

```text
5.1–5.5  → cardiology terminology
6.1–6.5  → medical history / medication discussion
7.1–7.5  → emergency escalation
```

Turn **7.5** is especially important when comparing emergency handling against Pipeline 1.

---

## 6.2 `Metric_Defn`

This defines Pipeline 2's metrics.

The terminology differs slightly from Pipeline 1 because the architecture has a unified multimodal core.

Important metrics include:

- `UPL_sec`
- `TTFA_sec`
- `TTS_total_time_sec`
- `E2E_Latency_sec`
- `Input_Audio_Tokens`
- `Transcribed_Text_Tokens`
- `Response_Lang_Tokens`
- `Output_Audio_Tokens`
- `Gemma_Core_TPS`
- `Input_Audio_Ingestion_TPS`
- `TTS_CPS`
- `RTF`
- `CMTT`
- `Turn_WER`
- `Turn_CER`

Again, use this sheet rather than assuming that similarly named metrics from the two pipelines are implemented identically.

---

## 6.3 `Pipeline Description`

This sheet documents the Pipeline 2 component stack.

The recorded components include:

| Component | Model |
|---|---|
| Mic/Speaker | AB 13X USB Audio |
| VAD | Silero VAD |
| ASR + Reasoning | Gemma-4-E4B-it |
| TTS | Coqui XTTS-v2 |
| TTS | AI4Bharat Indic Parler TTS |

The sheet also contains the reported model size/parameter and approximate VRAM information.

---

# 7. `ObjEval_Pipeline2.ods`

There is also a separate:

```text
ObjEval_Pipeline2.ods
```

It contains a Pipeline 2 objective-evaluation workbook with the same general structure:

```text
ObjEval_Pipeline2
Metric_Defn
Pipeline Description
```

### Which one should I open?

For normal navigation:

> **Start with `Eval_Pipeline2.ods`.**

Keep `ObjEval_Pipeline2.ods` as an additional Pipeline 2 objective-results workbook/reference.

If two files appear to contain the same type of information but you are trying to reproduce a specific old analysis, check both before deleting or replacing either one.

**Do not delete either workbook just because their names are similar.**

---

# 8. Qualitative assessments

The master comparison workbook also contains:

```text
P1 Assessment
P2 Assessment
```

These are important when you want to understand **why a response was judged good/bad**, rather than only looking at numerical latency/WER/CER.

They contain turn-level qualitative judgments around:

### Transcription + response quality

Questions to consider:

- Did ASR preserve the user's meaning?
- Were important medical entities preserved?
- Did transcription errors change the question?
- Did the response correctly interpret the transcript?

### Empathy / human-likeness

Look for observations such as:

- scripted/repetitive responses
- acknowledgement of patient emotion
- conversational naturalness
- inappropriate or delayed emotional response

### Clinical appropriateness

Look for:

- safe vs unsafe advice
- missed urgency
- incorrect medication reasoning
- inappropriate reassurance
- unnecessary generic advice
- appropriate emergency escalation

---

# 9. Where to look for the most important failure examples

If you only have a few minutes, inspect these turns.

## Pipeline 1 — critical examples

### Turn 5.1 — ECG / atrial fibrillation

The report describes an ASR error where:

```text
ECG → ICP
```

This changes the downstream interpretation and illustrates **acoustic-to-semantic error cascading**.

---

### Turn 5.4 — mitral valve regurgitation

The report describes corruption of a cardiology term into a nonsensical transcription.

This is useful for understanding why ordinary ASR word-error measurements can underestimate the clinical significance of a single medical-entity error.

---

### Turn 6.4 — Clopidogrel interaction

The report describes a medication-name corruption:

```text
Clopidogrel → "clubby dog rhythm"
```

The downstream reasoning then interprets the corrupted phrase as a different medical concept.

This is one of the clearest examples of the cascaded architecture's clinical-risk mechanism.

---

### Turn 7.5 — emergency scenario

The patient reports:

- crushing chest pressure
- pink/frothy sputum

The reported Pipeline 1 response is described as too passive and educational rather than immediately treating the situation as a medical emergency.

This is one of the most important rows in the entire evaluation.

---

## Pipeline 2 — critical examples

### Turn 6.4 — cross-language failure

The report highlights a case where the user speaks English about Clopidogrel, while the resulting transcript/response is produced in Hindi/Devanagari.

Use this turn to study the multilingual/contextual failure mode of Pipeline 2.

---

### Turn 7.5 — emergency response

Under the same emergency scenario, Pipeline 2 is reported to recognize the combination as a medical emergency and issue an immediate emergency-care directive.

This is the strongest qualitative contrast between the two architectures in the report.

---

# 10. Understanding the latency story

Do not look only at total end-to-end latency.

The results were designed to separate several stages.

### Pipeline 1

```text
ASR latency
     +
LLM latency
     =
UPL

VAD endpoint
     ↓
first audio
     =
TTFA

VAD endpoint
     ↓
complete TTS/output
     =
E2E latency
```

### Pipeline 2

```text
Gemma unified processing
     =
UPL

VAD endpoint
     ↓
first audio
     =
TTFA

VAD endpoint
     ↓
complete output
     =
E2E latency
```

Pipeline 2's particularly important issue is that **TTFA tracks closely with its unified processing delay** because the structured output/tag handling prevents early audio playback.

The report calls this the:

> **Structural Tag Blockade**

This is a key result, not just an implementation detail.

---

# 11. Understanding the RTF

`RTF` is the Real-Time Factor.

The results report approximately:

```text
Pipeline 1: 1.134
Pipeline 2: 1.148
```

Use the metric-definition sheets for the exact definition used in this evaluation.

Do not interpret RTF in isolation from TTFA.

A system can have a comparable synthesis RTF while still having a poor conversational experience if it takes too long before producing the first audio.

---

# 12. Research/problem documents

The ZIP also contains:

```text
Research-Problem-Reports.odt
Research Problem Reports.odt
Research Problem Reports2.odt
```

These are **research-direction/problem-definition documents**, not the primary objective-result spreadsheets.

They discuss problems identified from the experiments and possible future research directions.

Topics include:

- acoustic-to-semantic error propagation
- semantic-biased phonetic/Levenshtein correction
- multimodal urgency/emotion recognition
- asynchronous token streaming
- structural tag blockade
- multilingual/code-switched TTS instability
- acoustic hallucination/filler babble
- edge deployment and quantization

### Important distinction

Use:

```text
Report.odt
Comparison_Obj_Metrics.ods
Eval_Pipeline1.ods
Eval_Pipeline2.ods
```

for **what was actually evaluated and reported**.

Use:

```text
Research-Problem-Reports*.odt
```

for **research problems, proposed methods and future directions**.

Do not present a proposed method from these documents as if it were already implemented and benchmarked.

---

# 13. Recommended navigation for common questions

## "What was the final conclusion?"

```text
Open → Report.odt
```

Read the overall findings and conclusion.

---

## "Which pipeline was faster?"

```text
Open → Comparison_Obj_Metrics.ods
        → Comparative Objective Performance
```

Check:

```text
UPL
TTFA
RTF
```

---

## "Why was Pipeline 1 considered unsafe/problematic?"

```text
Open → Report.odt
        ↓
Find → Acoustic-to-Semantic Error Cascading
        ↓
Inspect → P1 Assessment
        ↓
Inspect individual turns 5.1, 5.4, 6.4, 7.5
```

---

## "Why was Pipeline 2 slower?"

```text
Open → Report.odt
        ↓
Find → Structural Tag Blockade
        ↓
Open → Eval_Pipeline2.ods
        → Metric_Defn
        → ObjEval_Pipeline2
```

---

## "What exactly does this metric mean?"

```text
Pipeline 1 metric
    → Eval_Pipeline1.ods
      → Metric_Defn

Pipeline 2 metric
    → Eval_Pipeline2.ods
      → Metric_Defn
```

---

## "What hardware/models were used?"

```text
Pipeline 1
    → Eval_Pipeline1.ods
      → Pipeline Description

Pipeline 2
    → Eval_Pipeline2.ods
      → Pipeline Description
```

---

## "Which turn demonstrates the emergency difference?"

```text
Pipeline 1 → P1 Assessment → 7.5
Pipeline 2 → P2 Assessment → 7.5
```

Then read the corresponding discussion in `Report.odt`.

---

# 14. Results folder map

```text
Complete Comparative Results/
│
├── Report.odt
│   └── Main/final interpretation of the evaluation
│
├── Comparison_Obj_Metrics.ods
│   ├── Comparative Objective Performance
│   │   └── Main P1 vs P2 numerical comparison
│   ├── P1 Assessment
│   │   └── P1 qualitative turn-level assessment
│   ├── P1 metrics definition
│   │   └── Definitions of P1 metrics
│   ├── P1 components
│   │   └── P1 hardware/model/component information
│   ├── P2 Assessment
│   │   └── P2 qualitative turn-level assessment
│   ├── P2 metrics definition
│   │   └── Definitions of P2 metrics
│   └── P2 components
│       └── P2 hardware/model/component information
│
├── Eval_Pipeline1.ods
│   ├── ObjEval_Pipeline1
│   ├── Metric_Defn
│   └── Pipeline Description
│
├── Eval_Pipeline2.ods
│   ├── ObjEval_Pipeline2
│   ├── Metric_Defn
│   └── Pipeline Description
│
├── ObjEval_Pipeline2.ods
│   └── Additional Pipeline 2 objective-evaluation workbook
│
├── Research-Problem-Reports.odt
│   └── Research problems / proposed future directions
│
├── Research Problem Reports.odt
│   └── Research problems / proposed future directions
│
└── Research Problem Reports2.odt
    └── Additional research-problem directions
```

---

# 15. Quick-start checklist for a new researcher

If someone is taking over this results folder, do this:

### Step 1 — Read the main report

Open:

```text
Report.odt
```

Understand:

- what Pipeline 1 is
- what Pipeline 2 is
- what the 35 turns represent
- what the major failures were
- what the final architectural trade-off was

### Step 2 — Verify the headline numbers

Open:

```text
Comparison_Obj_Metrics.ods
→ Comparative Objective Performance
```

Check the average row.

### Step 3 — Investigate Pipeline 1

Open:

```text
Eval_Pipeline1.ods
```

Use:

```text
ObjEval_Pipeline1
Metric_Defn
Pipeline Description
```

### Step 4 — Investigate Pipeline 2

Open:

```text
Eval_Pipeline2.ods
```

Use:

```text
ObjEval_Pipeline2
Metric_Defn
Pipeline Description
```

### Step 5 — Read individual clinical cases

Start with:

```text
5.1
5.4
6.4
7.5
```

especially when studying failure propagation and emergency handling.

### Step 6 — Only then read the research-problem documents

These explain where the project could go next.

---

# 16. Important interpretation note

The evaluation contains both **objective measurements** and **human/qualitative assessments**.

Do not reduce the entire comparison to a single number.

The central result is an architectural trade-off:

```text
                 Pipeline 1
                     │
        Faster / more stable / modular
                     │
                     │
              BUT ASR errors
                     │
                     ↓
        semantic / clinical error


                 Pipeline 2
                     │
       richer native speech understanding
                     │
       better medical-entity preservation
                     │
       stronger emergency interpretation
                     │
                     ↓
        BUT streaming/tag latency problem
```

The project report therefore concludes that neither architecture universally dominates the other.

For immediate deployment-oriented engineering, the cascaded architecture has the stronger operational profile.

For richer future speech understanding, the native multimodal direction has stronger potential, provided its streaming and synchronization problems are solved.

---

# 17. If you are preparing a new experiment

Before changing any result file:

1. Keep the original workbooks unchanged.
2. Make a new copy with a clear experiment/version name.
3. Record the exact model versions.
4. Record the hardware/GPU configuration.
5. Record the exact 35-turn dataset/evaluation set used.
6. Keep the same metric definitions if the goal is a direct comparison.
7. Do not overwrite the original average/comparison sheet.
8. Add a new results workbook for the new experiment.

This makes it possible to distinguish the **original reported benchmark** from later experiments.
