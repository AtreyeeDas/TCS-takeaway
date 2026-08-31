# CardioCare AI — Cascaded Speech Pipeline

## 1. What this folder contains

This folder contains the **cascaded CardioCare conversational speech pipeline** used as Pipeline 1 in the project evaluation.

The runtime path is:

```text
Microphone
   ↓
Silero VAD + lightweight noise reduction
   ↓
Whisper Large-v3-Turbo (streaming/endpointed ASR)
   ↓
Nemotron-4B-Mini-Hindi (clinical response generation)
   ↓
XTTS-v2 (multilingual speech synthesis + reference voice)
   ↓
Speaker/audio output
```

The accompanying project report compares this architecture with the separate Gemma multimodal pipeline. In the report, this pipeline is identified as:

**Whisper → Nemotron → XTTS**

The report describes the cascaded architecture as modular, easier to debug, independently optimizable, capable of explicit ASR medical prompting, and suitable for stable Blackwell deployment. Its main weakness is sequential latency and **acoustic-to-semantic error cascading**, where an ASR mistake can affect downstream medical reasoning.

---

## 2. Important: this is an edge/local project

The code is written for a local NVIDIA GPU workstation and expects the models to be available on the local filesystem.

The paths currently hard-coded in `src/config.py` are:

```text
/home/spark2/Models/whisper_large_v3_turbo
/home/spark2/Models/Nemotron-4-Mini-Hindi-4B-Instruct
/home/spark2/Models/llama_3_models/llama-3-8b
/home/spark2/Models/llama_3_models/llama-3.2-3b
/home/spark2/Models/XTTS-v2
/home/spark2/Models/silero-vad-master
```

If the project is moved to another machine, **these paths must be changed before running**.

The report states that the target hardware for the experiments was an **NVIDIA RTX PRO 5000 Blackwell (SM120)** workstation.

---

## 3. Files and folders

```text
cardio_care_ai3/
│
├── main.py
├── eval_transcript.py
│
├── src/
│   ├── config.py
│   ├── orchestrator.py
│   │
│   ├── audio/
│   │   └── mic_stream.py
│   │
│   ├── asr/
│   │   └── streaming_whisper.py
│   │
│   ├── llm/
│   │   ├── nemotron_engine.py
│   │   └── llama_engine.py
│   │
│   └── tts/
│       └── xtts_engine.py
│
├── my_voice.wav
├── my_voice_old.wav
├── Vikram_prof.wav
├── Ruhan_commanding.wav
├── Raju_natural.wav
├── Vidya_serious.wav
└── doctor_voice.wav
│
├── output_audio/
│   └── current_response.wav
│
├── evaluation_pipeline1_logs.csv
├── nemotron_logs.csv
└── objective_evaluation_pipeline2.csv
```

The `__pycache__` folders included in the archive are generated Python bytecode and are not required as source files.

### Main source files

| File | Purpose |
|---|---|
| `main.py` | Actual entry point for the cascaded application |
| `src/config.py` | Central configuration: model paths, audio settings, reference speaker, output directory |
| `src/orchestrator.py` | Connects microphone → ASR → LLM → TTS and records turn metrics |
| `src/audio/mic_stream.py` | Microphone capture, resampling, Wiener filtering and Silero VAD |
| `src/asr/streaming_whisper.py` | Hugging Face Whisper ASR and endpointing/partial transcription |
| `src/llm/nemotron_engine.py` | Nemotron clinical conversational model |
| `src/llm/llama_engine.py` | Alternative Llama engine; currently not active |
| `src/tts/xtts_engine.py` | XTTS-v2 multilingual voice cloning/synthesis |
| `eval_transcript.py` | Utility for calculating WER/CER from a specific CSV format |

---

## 4. Before running: required models

You need local copies of the following models/components.

### ASR

The code expects:

```text
/home/spark2/Models/whisper_large_v3_turbo
```

This is loaded by:

```python
pipeline(
    "automatic-speech-recognition",
    model=model_path,
    ...
)
```

The configured model is referred to in the code as **Whisper Large-v3-Turbo**.

### LLM

The active LLM is:

```text
/home/spark2/Models/Nemotron-4-Mini-Hindi-4B-Instruct
```

`src/orchestrator.py` imports and activates `NemotronEngine`.

The Llama implementation is present but commented out:

```python
# self.llm = LlamaEngine(Config.Llama_MODEL_3b)
```

Therefore **do not install/configure Llama just to run the current default pipeline**.

If someone wants to experiment with Llama, `src/llm/llama_engine.py` contains implementations for:

```text
llama-3-8b
llama-3.2-3b
```

but they are not the active configuration.

### TTS

The active TTS model is:

```text
/home/spark2/Models/XTTS-v2
```

The code loads XTTS-v2 directly and moves it to CUDA.

### Silero VAD

The microphone code expects a local Silero VAD repository:

```text
/home/spark2/Models/silero-vad-master
```

It is loaded with:

```python
torch.hub.load(
    repo_or_dir='/home/spark2/Models/silero-vad-master',
    model='silero_vad',
    source='local',
    onnx=False
)
```

So this is **not downloaded from the internet at runtime** by this code.

---

## 5. Required Python packages

There is no `requirements.txt` in this archive.

The source imports the following external packages:

```text
torch
transformers
numpy
pyaudio
librosa
scipy
TTS
torchaudio
pandas
jiwer
```

The standard Python modules such as `os`, `time`, `csv`, `subprocess`, etc. do not need installation.

`jiwer` is specifically required by `eval_transcript.py`.

Because this project was developed against a particular Blackwell/PyTorch/Transformers environment, **do not blindly upgrade all packages on the existing working machine**. The `main.py` file contains compatibility monkey-patches for newer Transformers/PyTorch behavior.

---

## 6. Audio input configuration

`src/config.py` contains:

```python
SAMPLE_RATE = 16000
CHUNK_SIZE = 480
CHANNELS = 2
INPUT_DEVICE_INDEX = 0
```

However, the actual microphone implementation in `src/audio/mic_stream.py` uses:

```text
hardware sample rate = 48000 Hz
target rate = 16000 Hz
```

The microphone stream is opened as:

```text
16-bit PCM
mono
48 kHz
```

and then downsampled to 16 kHz.

### Microphone device

The code assumes a specific audio setup.

It uses:

```python
INPUT_DEVICE_INDEX = 0
```

and `MicStream` retrieves that device directly.

The comment in the source identifies the configured device as an **AB13X USB Audio** device.

If the microphone is not device index 0 on the new machine:

1. inspect the PyAudio device list;
2. identify the correct microphone;
3. change `INPUT_DEVICE_INDEX` in `src/config.py`.

Do this before troubleshooting model inference.

---

## 7. How the microphone/VAD works

`MicStream` performs these steps:

```text
48 kHz microphone audio
        ↓
convert int16 → float32
        ↓
resample to 16 kHz
        ↓
3-point Wiener noise reduction
        ↓
512-sample frame
        ↓
Silero VAD
        ↓
speech frames accumulated
        ↓
~1.5 seconds of silence
        ↓
send complete phrase to Whisper
```

Important thresholds currently in the code:

- VAD speech threshold: `0.5`
- 512 samples at 16 kHz ≈ 32 ms
- silence endpoint: approximately `1.5 s`
- speech buffer shorter than approximately `0.5 s` is discarded by the Whisper endpoint logic
- Whisper streaming inference starts after at least `1 s` of accumulated speech
- Whisper has a 15-second safety limit for continuous rambling

The microphone is paused while the LLM and TTS are processing the final utterance.

---

## 8. Reference speaker audio

XTTS-v2 performs voice conditioning from a reference WAV.

The active setting in `src/config.py` is:

```python
SPEAKER_REFERENCE_WAV="./Ruhan_commanding.wav"
```

The archive already contains several candidate reference recordings:

```text
my_voice.wav
my_voice_old.wav
Vikram_prof.wav
Ruhan_commanding.wav
Raju_natural.wav
Vidya_serious.wav
doctor_voice.wav
```

To change the voice, edit:

```python
SPEAKER_REFERENCE_WAV="./YOUR_REFERENCE.wav"
```

The reference file must exist at the path used by the configuration.

Because the path is relative (`./...`), the safest way to run the project is from the **project root**, the directory containing `main.py`.

The XTTS engine computes the speaker conditioning latents from the reference recording once when the TTS engine is initialized.

---

## 9. Medical language behaviour

### Whisper

The ASR pipeline is run with:

```text
task = transcribe
```

The ASR implementation first obtains a language result.

For:

```text
Urdu
Punjabi
Nepali
Odia
```

the implementation performs a second transcription pass forcing:

```text
language = hi
```

and then reports the language as Hindi.

The orchestrator additionally normalizes detected language strings to:

```text
hi
en
```

for downstream routing.

### Nemotron

The active Nemotron prompt defines a clinical persona:

```text
Dr. Kavita
Indian cardiologist
empathetic
concise
reassuring
practical medical guidance
```

For Hindi/Hinglish input it requests Devanagari Hindi.

For English input it requests English/Latin script.

The model maintains a limited conversation history and caps generation at:

```text
max_new_tokens = 150
temperature = 0.6
do_sample = True
```

---

## 10. Running the application

### Step 1 — enter the project directory

```bash
cd cardio_care_ai3
```

### Step 2 — check the configuration

Open:

```text
src/config.py
```

Verify:

- Whisper model path
- Nemotron model path
- XTTS model path
- Silero VAD path in `mic_stream.py`
- microphone device index
- speaker reference WAV
- output directory

### Step 3 — start the application

```bash
python main.py
```

`main.py` performs two compatibility patches before creating the orchestrator:

1. adds a replacement `transformers.pytorch_utils.isin_mps_friendly`;
2. monkey-patches `torch.load` to force `weights_only=False`.

These patches are part of the current code and should not be removed casually if running the same environment.

### Step 4 — speak

After startup, the terminal should report that the pipeline is active.

Speak a complete patient utterance.

The system should:

```text
detect speech
→ wait for endpoint
→ print Whisper final transcription
→ generate Nemotron response
→ synthesize response with XTTS
→ play response
→ print turn statistics
```

Press:

```text
Ctrl+C
```

to stop.

---

## 11. Where generated output goes

XTTS writes generated audio to:

```text
output_audio/current_response.wav
```

Important: this is the **current response/chunk**, not a permanent archive of every conversation turn. Subsequent synthesis can overwrite the same file.

The orchestrator also creates:

```text
evaluation_logs.csv
```

in the current working directory.

Its CSV header contains:

```text
Timestamp
Detected_Lang
User_Input_ASR
LLM_Response
ASR_Latency_sec
LLM_Latency_sec
TTS_Total_Time_sec
TTFA_sec
E2E_Latency_sec
Input_Audio_Tokens
Transcribed_Text_Tokens
Response_Text_Tokens
Output_Audio_Tokens
ASR_Audio_Token_Rate_per_sec
LLM_TPS
TTS_CPS
RTF
Notes_Subjective_Eval
```

So **where you run `python main.py` matters** because `evaluation_logs.csv` is a relative path.

---

## 12. Runtime metrics

For every turn, the orchestrator prints and logs:

### ASR

- ASR latency
- estimated audio-token rate

### LLM

- LLM latency
- estimated tokens/sec

### TTS

- TTS processing time
- characters/sec
- real-time factor

### Overall

- TTFA
- end-to-end turnaround time

The token counts are **derived estimates**, not native tokenizer measurements.

The code estimates:

- audio tokens from `samples / 400`
- text tokens using language-dependent word-count multipliers
- output audio tokens from estimated speaking duration

Therefore these columns should be treated as the experiment's **calculated metrics**, not exact model token counts.

---

## 13. Existing evaluation files

The archive already contains:

### `evaluation_pipeline1_logs.csv`

This is the main Pipeline 1 evaluation table.

It contains:

- conversation number
- ground-truth script
- detected language
- ASR transcript
- LLM response
- ASR/LLM/TTS latency
- TTFA
- E2E latency
- throughput metrics
- Turn WER
- Turn CER

This is the most useful file for reviewing the existing cascaded-pipeline experiment.

### `nemotron_logs.csv`

This contains additional qualitative evaluation fields, including:

- ASR quality assessment
- response quality assessment
- empathy/human-likeness
- clinical appropriateness
- latency/throughput metrics
- WER/CER

### `objective_evaluation_pipeline2.csv`

This belongs to the **Gemma multimodal evaluation**, not the normal cascaded runtime. It is included in this archive but should not be confused with the Pipeline 1 execution output.

---

## 14. WER/CER utility — important packaging note

`eval_transcript.py` is a standalone WER/CER utility.

It expects a file named:

```text
nemotron_evaluation_logs.csv
```

and expects that file to contain at least:

```text
User_Input_ASR
Script
```

The current archive contains:

```text
nemotron_logs.csv
```

instead.

Therefore, **do not expect `python eval_transcript.py` to work unchanged with the files exactly as packaged**.

The script currently checks for:

```text
nemotron_evaluation_logs.csv
```

and exits if it cannot find it.

Also, `evaluation_pipeline1_logs.csv` already contains `Turn_WER` and `Turn_CER`, so for the packaged experiment you can use that file directly for the recorded per-turn error values.

If you intentionally want to reuse `eval_transcript.py`, first prepare a CSV with the exact columns it expects.

---

## 15. Expected research results

The accompanying CardioCare project report gives the following comparison for the cascaded Pipeline 1:

| Metric | Pipeline 1 |
|---|---:|
| Core processing latency | ~5.04 s |
| TTFA | ~2–5 s |
| TTS generation | 42.44 s |
| End-to-end latency | 47.12 s |
| Tokens/sec | ~24.53 |
| WER | 0.216 |
| CER | 0.139 |
| RTF | 1.134 |
| Medical entity preservation | Moderate |
| Pathological speech handling | Limited |
| Emergency recognition | Missed pulmonary edema case |
| Hardware stability | High |
| Streaming stability | High |

These are the **reported experimental results**, not guaranteed results on a newly configured machine. Re-running with different model versions, hardware, audio devices, drivers, or prompts may produce different numbers.

---

## 16. Main research finding

The project report identifies **acoustic-to-semantic error cascading** as a major weakness of this architecture.

Examples observed in the evaluation included:

```text
ECG → ICP
```

and incorrect medication/cardiology terminology transcription.

The problem is:

```text
spoken medical term
      ↓
ASR mistake
      ↓
incorrect transcript
      ↓
LLM reasons over incorrect text
      ↓
clinically inappropriate/hallucinated response
```

This is one of the main reasons the separate ASR/NLU error-detection work in the broader project was investigated.

---

## 17. Troubleshooting checklist

### Error: model path not found

Check `src/config.py`.

The paths are absolute and machine-specific.

### Error: Silero VAD cannot load

Check:

```text
/home/spark2/Models/silero-vad-master
```

and ensure it is a local Silero VAD repository containing the expected model.

### Error: microphone cannot open

Check:

- Linux audio device
- PyAudio installation
- `INPUT_DEVICE_INDEX`
- microphone permissions
- actual device sample-rate support

### Error: XTTS cannot load

Check:

```text
/home/spark2/Models/XTTS-v2
```

and ensure the XTTS model files, including `config.json`, are present.

### Error: reference speaker file not found

Check:

```python
Config.SPEAKER_REFERENCE_WAV
```

and remember that it is relative to the directory from which the program is launched.

### Error: `aplay` not found

The XTTS engine uses:

```bash
aplay -q current_response.wav
```

for playback.

The Linux `aplay` utility therefore needs to be available.

### CUDA/Blackwell issues

The source was explicitly adapted for the Blackwell environment. In particular:

- ASR uses FP16 when configured as `float16`.
- Nemotron uses BF16.
- XTTS is moved to CUDA after speaker conditioning.
- `main.py` contains compatibility patches.

Avoid changing precision or dependency versions without testing the full pipeline.

---

## 18. If handing this project to another machine

The minimum handover checklist is:

```text
[ ] Copy this project folder
[ ] Copy/install Python dependencies
[ ] Install/prepare local Whisper model
[ ] Install/prepare local Nemotron model
[ ] Install/prepare local XTTS-v2 model
[ ] Install/prepare local Silero VAD repository
[ ] Add/check speaker reference WAV
[ ] Update every hard-coded model path
[ ] Identify microphone device
[ ] Update INPUT_DEVICE_INDEX
[ ] Verify CUDA/PyTorch environment
[ ] Run python main.py
[ ] Make one test utterance
[ ] Verify output_audio/current_response.wav
[ ] Verify evaluation_logs.csv is being written
```

---

## 19. Current active configuration

The default active path is:

```text
MicStream
    ↓
StreamingWhisper
    ↓
NemotronEngine
    ↓
MultilingualTTSEngine / XTTS-v2
```

The Llama engine is present but inactive.

The current default reference voice is:

```text
Ruhan_commanding.wav
```

The current TTS output directory is:

```text
./output_audio
```

---

## 20. Relationship to the second CardioCare project

There is a separate folder/project for the **Gemma native-audio multimodal pipeline**.

Do not mix the two implementations.

This folder is the:

```text
Pipeline 1:
Whisper → Nemotron → XTTS
```

The other project is:

```text
Pipeline 2:
Gemma Audio → TTS
```

The project report evaluates both using the same CardioCare evaluation framework.

For the reported comparison, Pipeline 1 was the more mature/stable architecture, while the Gemma pipeline showed stronger speech understanding and medical-entity preservation but had streaming/synchronization instability.
