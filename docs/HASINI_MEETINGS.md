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
| 2 | `meetings/m02_open_asr_baseline.ipynb` | Runs 2 open recognizers (Whisper-large-v3-turbo; wav2vec2-large, trained on native US audiobooks) on the target clips; accuracy per group and per first language | `results/asr_human.csv` | Replicating her result with open models; grouping by L1 instead of country (RQ1) |
| 3 | `meetings/m03_voice_cloning.ipynb` | F5-TTS clones each speaker saying the target text from the reference clip; speaker similarity (ECAPA); rates 10 clones by ear | `results/clones.csv`, `listening_ratings.csv` | What zero-shot voice cloning is; listening as a check |
| 4 | `meetings/m04_fidelity_check.ipynb` | Same recognizers on the clones; human vs. clone gap per group (slope gamma), words fixed by cloning | `results/asr_clones.csv`, `fidelity_cfg2.json` | RQ2 part 1: does cloning soften accents? |
| 5 | `meetings/m05_calibration.ipynb` | Sweeps F5-TTS guidance strength on a calibration half, picks a setting by the preregistered rule, checks it on the other half | `results/sweep.csv`, `calibration.json` | RQ2 part 2 |
| 6 | `meetings/m06_command_speech.ipynb` | Generates the 32 voice commands for 3 speakers per group with the chosen setting | `results/commands.csv` | RQ3 data: same command, every accent |
| 7 | `meetings/m07_agent_eval.ipynb` | Whisper + two agents (rule parser; Qwen3-4B LLM) on the commands; clean-text control, success by sound condition, EAR | `results/agent.csv` | RQ3: when do small word errors break actions? |
| 8 | - | Writes results into the paper draft with us | paper sections | Writing up |

## Rules for every notebook

- Runs top to bottom on a free Colab T4, saves to `MyDrive/voice_project/`, and is safe to re-run.
- Opens with why the step matters, in two or three sentences, and ends with "bring to next meeting".
- Uses only the `voice` library from this repo; method changes go into the library, not the notebook.
- We run it end to end on Hopper before giving it to her.

Stage code lives in `src/voice/stages.py`; `notebooks/meetings/make_meetings.py` writes m02-m07.

## Tested

All seven notebooks were run in order on Hopper (fresh `pip install -e .[speech]`, MIG A100
slice) on 20 speakers, 2 per country; m07 needs a 20 GB slice (a Colab T4 has 15 GB).
Smoke-test numbers (2 speakers per group, not findings): Whisper recognized every F5 clone
perfectly, so clone gaps were 0 and the slope was about 0 at every guidance strength (1-3).
If this holds on the full set, cloning erases the accent gap entirely (RQ2) and guidance
strength cannot restore it.
In m07 the rule parser solves 32/32 commands from perfect text and Qwen3-4B 23/32 (its misses
are excluded for that agent). Two fixes came out of the test run: F5-TTS dropped the last words
of short commands (now punctuated, with a 0.4 s/word floor under 12 words), and exact-match
scoring penalized harmless wording ("witness drafts" for "drafts"); text arguments now pass when
every expected word appears, numbers must be equal.

## Open items on our side

- **Meeting 5 uses a simple knob.** The real F5-TTS backend does not yet apply APCG (with
  `guidance_alpha != 0` it only scales CFG strength; `run_apcg_flow_matching_loop` runs only in
  mock mode). Meeting 5 therefore sweeps guidance strength. APCG should plug into the same sweep;
  given the smoke test, it is likely needed.
- Six of her speakers are not on OSF (bengali1, bengali21, bengali22, thai22, punjabi1, pahari1);
  meeting 1 asks her to upload them from her old scraper cache.
- `notebooks/01-03` are earlier walkthroughs (02 and 03 run in simulated mock mode). Keep them as
  background reading; the meeting notebooks replace them.
