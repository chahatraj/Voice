# Meeting plan for Hasini

One step of the pipeline per meeting. Each meeting Hasini gets one Colab notebook that runs one
stage on her 331 GMU speakers, plus a short "bring to next meeting" list. The method and code are
ours; she runs it, checks the output, and reports what she sees. Later we scale the same stages
on Hopper.

The pipeline (slide "Bigger idea"):

    1 Real voice  ->  2 Target task  ->  3 Controlled TTS  ->  4 Local ASR  ->  5 Action

Where she is: her study answered the three starting questions (native vs. non-native gap,
resource level, word-level errors) with Apple, Vosk, Meta and Wispr. She has not started the
proposed RQ1-RQ3.

| Meeting | Notebook | She does | Output | Teaches |
|---|---|---|---|---|
| **1** | `meetings/m01_build_paired_dataset.ipynb` | Downloads the 331 recordings from OSF, cuts each one into a reference clip and a held-out target clip, checks flagged cuts by ear | `gmu_paired/manifest.csv` + clips on Drive | Why a held-out human sample is needed before trusting synthetic speech; data quality checks |
| 2 | `m02_open_asr_baseline` (to build) | Runs 2 open recognizers (Whisper-large-v3-turbo, Parakeet-TDT-v3) on the target clips; WER per speaker and per L1 | `asr_human.csv` | Replicating her result with open models; grouping by L1 instead of country (RQ1) |
| 3 | `m03_voice_cloning` (to build) | F5-TTS clones each speaker saying the target text from the reference clip; listens to 10 clones | clones on Drive | What zero-shot voice cloning is; listening as a check |
| 4 | `m04_fidelity_check` (to build) | Same recognizers on the clones; compares human vs. clone gaps per L1 (slope gamma) | `fidelity.csv`, one plot | RQ2 part 1: does cloning soften accents? |
| 5 | `m05_calibration` (to build, after our method is ready) | Runs our calibration sweep and picks the setting that restores the human gaps | sweep table + plot | RQ2 part 2 |
| 6 | `m06_task_speech` (to build) | Generates the 32 voice commands in every accent with the calibrated cloner | command clips | RQ3 data: same command, every accent |
| 7 | `m07_agent_eval` (to build) | Recognizer + agent on the commands; scores task failures and the amplification ratio | `agent_results.csv` | RQ3: when do small word errors break actions? |
| 8 | - | Writes results into the paper draft with us | paper sections | Writing up |

## Rules for every notebook

- Runs top to bottom on a free Colab T4, saves to `MyDrive/voice_project/`, and is safe to re-run.
- Opens with why the step matters, in two or three sentences, and ends with "bring to next meeting".
- Uses only the `voice` library from this repo; method changes go into the library, not the notebook.
- We run it end to end on Hopper before giving it to her.

## Open items on our side

- **Meeting 5 depends on us.** The real F5-TTS backend (`src/voice/models/tts.py`) does not yet
  apply APCG: with `guidance_alpha != 0` it only scales the usual CFG strength. The guided ODE
  step (`run_apcg_flow_matching_loop`) is tested only in mock mode. It must run inside F5-TTS
  sampling before meeting 5.
- Six of her speakers are not on OSF (bengali1, bengali21, bengali22, thai22, punjabi1, pahari1);
  meeting 1 asks her to upload them from her old scraper cache.
- `notebooks/01-03` are earlier walkthroughs (02 and 03 run in simulated mock mode). Keep them as
  background reading; the meeting notebooks replace them.
