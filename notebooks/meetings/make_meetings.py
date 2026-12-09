"""Writes the meeting notebooks m02-m07 (m01 is written by hand). Run after editing:

python notebooks/meetings/make_meetings.py
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
COLAB = "https://colab.research.google.com/github/chahatraj/Voice/blob/main/notebooks/meetings/"


def setup(extras: bool) -> str:
    pkg = '"-e", str(REPO) + "[speech]"' if extras else '"-e", str(REPO)'
    return f"""import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT = Path("/content/drive/MyDrive/voice_project")
    REPO = Path("/content/Voice")
    if REPO.exists():
        subprocess.run(["git", "-C", str(REPO), "pull", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "-q", "https://github.com/chahatraj/Voice.git", str(REPO)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pkg}], check=True)
    sys.path.insert(0, str(REPO / "src"))
else:  # running on our own machines
    PROJECT = Path(os.environ.get("VOICE_PROJECT", "voice_project")).resolve()

DATA = PROJECT / "gmu_paired"        # built in meeting 1
RESULTS = PROJECT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

import torch, pandas as pd
from IPython.display import Audio, display
from voice import stages
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (switch the runtime to T4 GPU)")"""


def header(n: int, title: str, why: str, minutes: str) -> list:
    return [
        md(
            f"# Meeting {n}: {title}\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}m0{n}_{SLUGS[n]}.ipynb)\n\n"
            f"{why}\n\n"
            f"**Before you start:** `Runtime -> Change runtime type -> T4 GPU`, then run the cells top to "
            f"bottom. Time: {minutes}. Everything is saved to `MyDrive/voice_project/`; if Colab "
            "disconnects, run everything again and finished work is skipped."
        ),
        md("## Setup"),
    ]


SLUGS = {
    2: "open_asr_baseline",
    3: "voice_cloning",
    4: "fidelity_check",
    5: "calibration",
    6: "command_speech",
    7: "agent_eval",
}


def m02():
    C = header(
        2,
        "Open speech recognizers on real speech",
        "**Goal today:** run two open speech recognizers on the held-out human clips from meeting 1, "
        "and see whether your earlier findings (native speakers recognized better; Thai and Cambodian "
        "speakers lowest) hold for open models. Then group speakers by **first language** instead of "
        "country: that is our RQ1.\n\n"
        "| Recognizer | Trained on |\n|---|---|\n"
        "| Whisper large-v3-turbo (OpenAI) | about 5 million hours of web audio, many languages and accents |\n"
        "| wav2vec2 large (Meta) | 960 hours of audiobooks, almost all read by native US English speakers |\n\n"
        "Because every speaker reads the same words, any difference between groups comes from how they "
        "sound, not what they say.",
        "about 20 minutes",
    )
    C.append(code(setup(extras=False)))
    C.append(md("## Settings"))
    C.append(
        code(
            "PER_GROUP = None   # None = every usable speaker; a number = at most that many per group"
        )
    )
    C.append(
        md(
            "## Step 1. Load your dataset\nOnly speakers whose cut passed the meeting-1 checks are used."
        )
    )
    C.append(
        code("""people = stages.take_per_group(stages.load_dataset(DATA), PER_GROUP)
display(people.groupby("group").size().rename("speakers").to_frame())""")
    )
    C.append(
        md(
            "## Step 2. Transcribe the target clips\nEach recognizer writes down what it hears; we score it against the passage text with word error rate (WER), as you did with jiwer. Accuracy = 100 x (1 - WER)."
        )
    )
    C.append(
        code("""KEEP = ["group", "country", "l1_language", "is_native", "joshi_class"]
for name in ["whisper", "wav2vec2"]:
    asr = stages.SpeechRecognizer(name)
    human = stages.transcribe_table(people, "target_audio_path", "target_text", asr,
                                    RESULTS / "asr_human.csv", root=DATA, keep_cols=KEEP)
    del asr; torch.cuda.empty_cache()
human = human[human.speaker_id.isin(people.speaker_id)]
human.head()""")
    )
    C.append(
        md(
            "## Step 3. Accuracy by group\nThe interval is a 95% bootstrap confidence interval: with few speakers in a group (Cambodia, Sri Lanka) it is wide, so small differences there are not reliable."
        )
    )
    C.append(
        code(
            """table = stages.group_summary(human, "accuracy_pct", by=["asr_model", "group"])
display(table.pivot(index="group", columns="asr_model", values="mean").sort_values("whisper", ascending=False))"""
        )
    )
    C.append(code("""import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (name, t) in zip(axes, table.groupby("asr_model")):
    t = t.sort_values("mean")
    ax.barh(t.group, t["mean"], xerr=[t["mean"] - t.ci_low, t.ci_high - t["mean"]], color="#8fb3de")
    ax.set_title(name); ax.set_xlabel("accuracy (%)"); ax.set_xlim(left=max(0, t.ci_low.min() - 5))
plt.tight_layout()"""))
    C.append(
        md(
            "## Step 4. Compare with your earlier systems (optional)\nUpload your results sheet as CSV to `voice_project/hasini_results.csv` (columns `Speaker ID`, `Accuracy`). Your scores used the whole passage; these use only the held-out part, so expect a close but not identical picture."
        )
    )
    C.append(code("""prior = PROJECT / "hasini_results.csv"
if prior.exists():
    apple = pd.read_csv(prior).rename(columns={"Speaker ID": "speaker_id"})
    apple["apple_accuracy"] = apple.Accuracy.astype(str).str.rstrip("%").astype(float)
    both = human[human.asr_model == "whisper"].merge(apple[["speaker_id", "apple_accuracy"]], on="speaker_id")
    print("speakers in both:", len(both), "| correlation:", round(both.accuracy_pct.corr(both.apple_accuracy, method="spearman"), 2))
    both.plot.scatter("apple_accuracy", "accuracy_pct", alpha=0.5, title="Apple vs Whisper, per speaker")
else:
    print("No hasini_results.csv yet; skip this step.")"""))
    C.append(
        md(
            "## Step 5. First language instead of country (RQ1)\nPakistan alone has speakers of Urdu, Punjabi, Pashto, Sindhi, Hindko and Pahari. Grouping by country hides that. Here we group by first language (only languages with at least 3 speakers) and ask which grouping explains more of the variation. The Kruskal-Wallis H statistic is larger when groups differ more."
        )
    )
    C.append(
        code(
            """from scipy.stats import kruskal
w = human[(human.asr_model == "whisper") & ~human.is_native]
for col in ["country", "l1_language"]:
    groups = [g.accuracy_pct.values for _, g in w.groupby(col) if len(g) >= 3]
    if len(groups) >= 2:
        print(f"{col:12s}: {len(groups)} groups, H = {kruskal(*groups).statistic:.1f}")
    else:
        print(f"{col:12s}: fewer than 2 groups with 3+ speakers")
big = w.groupby("l1_language").filter(lambda g: len(g) >= 3)
display(stages.group_summary(big, "accuracy_pct", by=["l1_language"]).sort_values("mean"))"""
        )
    )
    C.append(md("## Step 6. Which words fail, for whom?"))
    C.append(
        code(
            """ww = human[human.asr_model == "whisper"].assign(word=lambda d: d.wrong_words.fillna("").str.split(", ")).explode("word")
ww = ww[ww.word != ""]
top = ww.groupby(["group", "word"]).size().rename("speakers").reset_index().sort_values("speakers", ascending=False)
display(top.groupby("group").head(4).sort_values(["group", "speakers"], ascending=[True, False]))"""
        )
    )
    C.append(
        md(
            """## Bring to the next meeting
1. The Step 3 table and plot. Does the order of groups match your Apple results? Where does it differ?
2. Which recognizer shows the bigger native vs. non-native gap, and why might the audiobook-trained one behave differently?
3. Step 5: does first language explain more than country? Name one first language whose speakers score very differently from their country's average.
4. Two words from Step 6 that fail for one group but not others, and a guess at the sound that causes it.

**Next meeting:** we teach a voice-cloning model to speak in each of your speakers' voices."""
        )
    )
    return C


def m03():
    C = header(
        3,
        "Voice cloning",
        "**Goal today:** make every speaker say the held-out sentences *without recording them*. "
        "A zero-shot voice cloner (F5-TTS) listens to the short reference clip from meeting 1 and then "
        "speaks any text we give it in that voice.\n\n"
        "This is the key tool of the project: once it works, we can make every speaker say any command "
        "(meeting 6). But we can only trust it if the clone keeps the speaker's **accent**, not just their "
        "voice. Today we make the clones and listen; next meeting we measure.",
        "about 30-40 minutes (cloning is the slow part)",
    )
    C.append(code(setup(extras=True)))
    C.append(md("## Settings"))
    C.append(code("""PER_GROUP = None     # None = every usable speaker
CFG = 2.0            # F5-TTS default guidance strength; meeting 5 explores this"""))
    C.append(
        md(
            "## Step 1. One speaker first\nThree clips: what the cloner hears, what it makes, and the real person saying the same words."
        )
    )
    C.append(
        code(
            """people = stages.take_per_group(stages.load_dataset(DATA), PER_GROUP)
cloner = stages.VoiceCloner()
one = people[people.speaker_id.str.startswith("khmer")].head(1)
one = one if len(one) else people.head(1)
clones = stages.clone_table(one, cloner, RESULTS / "clones.csv", root=PROJECT,
                            out_subdir=f"synth/target/cfg{CFG:g}", cfg_strength=CFG)
r, c = one.iloc[0], clones[clones.speaker_id == one.iloc[0].speaker_id].iloc[-1]
print(r.speaker_id, "|", r.group)
print("1. Reference clip (input):"); display(Audio(str(DATA / r.ref_audio_path)))
print("2. Clone saying the held-out text:"); display(Audio(str(PROJECT / c.audio_path)))
print("3. The real speaker saying it:"); display(Audio(str(DATA / r.target_audio_path)))"""
        )
    )
    C.append(md("Does 2 sound like the same person as 3? Is the accent as strong?"))
    C.append(
        md(
            "## Step 2. Clone everyone\nSpeakers whose reference clip is longer than 11.5 s are skipped (`ref_too_long`): the cloner cuts longer prompts, which breaks its alignment with the text."
        )
    )
    C.append(
        code(
            """clones = stages.clone_table(people, cloner, RESULTS / "clones.csv", root=PROJECT,
                            out_subdir=f"synth/target/cfg{CFG:g}", cfg_strength=CFG)
clones = clones[clones.setting == f"cfg{CFG:g}"]
display(clones.status.value_counts())"""
        )
    )
    C.append(
        md(
            "## Step 3. Does the clone sound like the same person?\nA speaker-recognition model turns each clip into a voice fingerprint; we compare the clone with the real held-out clip (cosine similarity, 1 = identical). For scale we also compare real clips of two *different* speakers."
        )
    )
    C.append(code("""import numpy as np
ok = clones[clones.status == "ok"].merge(people[["speaker_id", "target_audio_path"]], on="speaker_id")
ok["similarity"] = stages.speaker_similarity(zip([PROJECT / p for p in ok.audio_path], [DATA / p for p in ok.target_audio_path]))
rng = np.random.default_rng(0)
other = rng.permutation(len(ok))
ok["different_speaker"] = stages.speaker_similarity(zip([DATA / p for p in ok.target_audio_path], [DATA / ok.target_audio_path.iloc[j] for j in other]))
ok[["speaker_id", "group", "similarity", "different_speaker"]].to_csv(RESULTS / "clone_similarity.csv", index=False)
display(ok.groupby("group")[["similarity", "different_speaker"]].mean().round(2))"""))
    C.append(
        md(
            "## Step 4. Listen and rate (10 speakers)\nFor each speaker play the real clip, then the clone. In the `rating` column write **same** (accent as strong), **weaker**, or **stronger**. Your ears are the check on the numbers next meeting."
        )
    )
    C.append(
        code(
            """pick = pd.concat([ok[ok.is_native].sample(min(2, ok.is_native.sum()), random_state=1),
                  ok[~ok.is_native].sample(min(8, (~ok.is_native).sum()), random_state=1)])
for _, r in pick.iterrows():
    print(r.speaker_id, "|", r.group); display(Audio(str(DATA / r.target_audio_path))); display(Audio(str(PROJECT / r.audio_path)))
sheet = RESULTS / "listening_ratings.csv"
if not sheet.exists():
    pick[["speaker_id", "group"]].assign(rating="").to_csv(sheet, index=False)
print("Fill in the rating column in", sheet)"""
        )
    )
    C.append(
        md(
            """## Bring to the next meeting
1. Step 3 table: are clones closer to their own speaker than two different speakers are? Is that true for every group?
2. Your 10 ratings. Did accents sound weaker in the clones? For which groups?
3. How many speakers were `ref_too_long`, and from which groups? (Could skipping them bias our sample?)

**Next meeting:** we run the recognizers on the clones and measure, group by group, whether clones are recognized as well as, better than, or worse than the real people."""
        )
    )
    return C


def m04():
    C = header(
        4,
        "Do clones keep the accent? (RQ2, part 1)",
        "**Goal today:** measure whether voice cloning softens accents.\n\n"
        "For each group we compute the **gap**: how much worse the recognizer does on that group than on "
        "native speakers. We do this twice, on the real held-out clips and on the clones of the same "
        "people saying the same words. If cloning keeps accents, the two gaps match. We summarize with "
        "the **slope** of clone gap against human gap:\n\n"
        "- slope near 1: clones keep the real gaps\n- slope below 1: cloning softens accents (clones are *easier* to recognize than the people)\n- slope above 1: cloning exaggerates them",
        "about 15 minutes",
    )
    C.append(code(setup(extras=False)))
    C.append(md("## Settings"))
    C.append(code("CFG = 2.0   # the clones from meeting 3"))
    C.append(md("## Step 1. Transcribe the clones"))
    C.append(code("""people = stages.load_dataset(DATA)
clones = pd.read_csv(RESULTS / "clones.csv")
clones = clones[(clones.setting == f"cfg{CFG:g}") & (clones.status == "ok")]
clones["target_text"] = clones["text"]
KEEP = ["group", "l1_language", "is_native", "setting", "cfg_strength"]
for name in ["whisper", "wav2vec2"]:
    asr = stages.SpeechRecognizer(name)
    syn = stages.transcribe_table(clones, "audio_path", "target_text", asr, RESULTS / "asr_clones.csv",
                                  root=PROJECT, key_cols=("speaker_id", "setting"), keep_cols=KEEP)
    del asr; torch.cuda.empty_cache()
human = pd.read_csv(RESULTS / "asr_human.csv")
syn = syn[syn.setting == f"cfg{CFG:g}"]"""))
    C.append(md("## Step 2. Human gap vs clone gap, per group"))
    C.append(
        code(
            """import matplotlib.pyplot as plt
reports = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, name in zip(axes, ["whisper", "wav2vec2"]):
    rep, tab = stages.fidelity_report(human[human.asr_model == name], syn[syn.asr_model == name])
    reports[name] = rep
    print(f"{name}: slope = {rep.retention_slope_gamma:.2f} (95% CI {rep.retention_slope_ci[0]:.2f}-{rep.retention_slope_ci[1]:.2f}), "
          f"rank agreement (Spearman) = {rep.l1_spearman_rho:.2f}, native clone vs human: {rep.native_wer_delta_pp:+.1f} pts")
    display(tab)
    ax.scatter(tab.human_gap_pts, tab.clone_gap_pts)
    for _, r in tab.iterrows(): ax.annotate(r.group, (r.human_gap_pts, r.clone_gap_pts), fontsize=8)
    lim = max(tab.human_gap_pts.max(), tab.clone_gap_pts.max(), 1) * 1.15
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="clones keep the gap")
    ax.plot([0, lim], [0, rep.retention_slope_gamma * lim], color="#e07a5f", label=f"fitted slope {rep.retention_slope_gamma:.2f}")
    ax.set_xlabel("human gap to native (points)"); ax.set_ylabel("clone gap to native (points)"); ax.set_title(name); ax.legend()
plt.tight_layout()
stages.save_json({k: v.to_dict() for k, v in reports.items()}, RESULTS / "fidelity_cfg2.json")"""
        )
    )
    C.append(
        md(
            '## Step 3. Which words do clones get right that people did not?\nIf cloning softens accents, the words people struggled with (consonant clusters, "th") should be the ones that get fixed in the clones.'
        )
    )
    C.append(
        code(
            """def wrong(df):
    return df.assign(word=df.wrong_words.fillna("").str.split(", ")).explode("word").query("word != ''")
h = wrong(human[(human.asr_model == "whisper") & ~human.is_native & human.speaker_id.isin(syn.speaker_id)])
s = wrong(syn[(syn.asr_model == "whisper") & ~syn.is_native])
cmp = pd.DataFrame({"people": h.word.value_counts(), "clones": s.word.value_counts()}).fillna(0).astype(int)
display(cmp.assign(fixed_by_cloning=cmp.people - cmp.clones).sort_values("fixed_by_cloning", ascending=False).head(12))"""
        )
    )
    C.append(md("## Step 4. Do the numbers agree with your ears?"))
    C.append(code("""sheet = RESULTS / "listening_ratings.csv"
if sheet.exists():
    ratings = pd.read_csv(sheet).merge(human[human.asr_model == "whisper"][["speaker_id", "accuracy_pct"]], on="speaker_id") \\
        .merge(syn[syn.asr_model == "whisper"][["speaker_id", "accuracy_pct"]], on="speaker_id", suffixes=("_human", "_clone"))
    ratings["clone_minus_human"] = ratings.accuracy_pct_clone - ratings.accuracy_pct_human
    display(ratings)"""))
    C.append(
        md(
            """## Bring to the next meeting
1. The slope and its interval for each recognizer. Is it below 1? Does the interval include 1?
2. The scatter plot. Which groups lose the most of their gap in the clones?
3. The Step 3 table: are the "fixed" words the consonant-cluster and "th" words from your paper?
4. Step 4: when you rated an accent "weaker", did the recognizer also do better on the clone?

**Next meeting:** can we turn a knob on the cloner so clones keep the real gaps (slope close to 1)?"""
        )
    )
    return C


def m05():
    C = header(
        5,
        "Calibrating the cloner (RQ2, part 2)",
        "**Goal today:** find a setting of the voice cloner under which clones keep the real accent gaps "
        "(slope close to 1), without making native speakers' clones harder to recognize.\n\n"
        "The knob today is **guidance strength** (`cfg_strength`): how strongly the cloner follows its "
        "inputs, including the reference clip. We try several values on a **calibration** half of the "
        "speakers, pick the best, then check it on the other half, so we don't fool ourselves by tuning "
        "and grading on the same people.\n\n"
        "*Note:* this is a first, simple knob. Our team is building a more targeted method that pushes the "
        "cloner specifically along the accent direction (APCG). It will plug into the same sweep.",
        "about 40 minutes",
    )
    C.append(code(setup(extras=True)))
    C.append(md("## Settings"))
    C.append(
        code(
            """SETTINGS = [1.0, 2.0, 3.0, 4.0]   # guidance strengths to try (2.0 is the default from meeting 3)
PER_GROUP = 8                      # calibration speakers per group
ASR = "whisper\""""
        )
    )
    C.append(md("## Step 1. Split speakers into calibration and check halves"))
    C.append(code("""import zlib
people = stages.load_dataset(DATA)
people["half"] = ["calibration" if zlib.crc32(s.encode()) % 2 == 0 else "check" for s in people.speaker_id]
calib = stages.take_per_group(people[people.half == "calibration"], PER_GROUP)
display(calib.groupby("group").size().rename("calibration speakers").to_frame())"""))
    C.append(md("## Step 2. Clone the calibration speakers at every setting"))
    C.append(code("""cloner = stages.VoiceCloner()
for cfg in SETTINGS:
    stages.clone_table(calib, cloner, RESULTS / "clones.csv", root=PROJECT,
                       out_subdir=f"synth/target/cfg{cfg:g}", cfg_strength=cfg)
del cloner; torch.cuda.empty_cache()
clones = pd.read_csv(RESULTS / "clones.csv")
clones = clones[clones.speaker_id.isin(calib.speaker_id) & (clones.status == "ok")]
clones["target_text"] = clones["text"]"""))
    C.append(md("## Step 3. Transcribe and measure each setting"))
    C.append(code("""asr = stages.SpeechRecognizer(ASR)
syn = stages.transcribe_table(clones, "audio_path", "target_text", asr, RESULTS / "asr_clones.csv", root=PROJECT,
                              key_cols=("speaker_id", "setting"), keep_cols=["group", "l1_language", "is_native", "setting", "cfg_strength"])
del asr; torch.cuda.empty_cache()
human = pd.read_csv(RESULTS / "asr_human.csv").query("asr_model == @ASR")
syn = syn[(syn.asr_model == ASR) & syn.speaker_id.isin(calib.speaker_id)]
rows, reports = [], []
for cfg in SETTINGS:
    s = syn[syn.cfg_strength == cfg]
    c = clones[clones.cfg_strength == cfg].merge(people[["speaker_id", "target_audio_path"]], on="speaker_id")
    sim = stages.speaker_similarity(zip([PROJECT / p for p in c.audio_path], [DATA / p for p in c.target_audio_path]))
    rep, _ = stages.fidelity_report(human, s, timbre=sim)
    reports.append(rep)
    rows.append({"cfg_strength": cfg, "slope": rep.retention_slope_gamma, "slope_low": rep.retention_slope_ci[0],
                 "slope_high": rep.retention_slope_ci[1], "native_change_pts": rep.native_wer_delta_pp,
                 "same_voice": rep.mean_timbre_similarity, "passes_all_checks": rep.passes_fidelity_gate})
sweep = pd.DataFrame(rows).round(3)
sweep.to_csv(RESULTS / "sweep.csv", index=False)
display(sweep)"""))
    C.append(
        code(
            """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.axhspan(0.85, 1.15, color="#cfe3cf", label="target zone")
ax.errorbar(sweep.cfg_strength, sweep.slope, yerr=[sweep.slope - sweep.slope_low, sweep.slope_high - sweep.slope], marker="o")
ax.set_xlabel("guidance strength"); ax.set_ylabel("slope (clone gap / human gap)"); ax.legend(); plt.tight_layout()"""
        )
    )
    C.append(
        md(
            "## Step 4. Pick a setting\nThe rule (decided before seeing results): among settings that keep native clones as easy to recognize as native people (within 2 points) and still sound like the speaker, take the slope closest to 1."
        )
    )
    C.append(code("""best, passed = stages.pick_setting(reports)
choice = {"cfg_strength": best.guidance_alpha, "slope": best.retention_slope_gamma, "passes_all_checks": passed,
          "why_not": list(best.gate_reasons), "calibration_speakers": int(len(calib))}
stages.save_json(choice, RESULTS / "calibration.json")
choice"""))
    C.append(
        md(
            "If `passes_all_checks` is False for every setting, no guidance strength restores the real gaps. That is a result, not a bug: write it down. It is why we are building the targeted method."
        )
    )
    C.append(
        md(
            "## Step 5. Check it on the other half\nClone the check speakers at the chosen setting and the default, and compare slopes. If the chosen setting only looked good by luck, it won't hold here."
        )
    )
    C.append(
        code(
            """check = stages.take_per_group(people[people.half == "check"], PER_GROUP)
cloner = stages.VoiceCloner()
for cfg in sorted({2.0, choice["cfg_strength"]}):
    stages.clone_table(check, cloner, RESULTS / "clones.csv", root=PROJECT, out_subdir=f"synth/target/cfg{cfg:g}", cfg_strength=cfg)
del cloner; torch.cuda.empty_cache()
cc = pd.read_csv(RESULTS / "clones.csv").query("status == 'ok'")
cc = cc[cc.speaker_id.isin(check.speaker_id)].assign(target_text=lambda d: d.text)
asr = stages.SpeechRecognizer(ASR)
syn2 = stages.transcribe_table(cc, "audio_path", "target_text", asr, RESULTS / "asr_clones.csv", root=PROJECT,
                               key_cols=("speaker_id", "setting"), keep_cols=["group", "l1_language", "is_native", "setting", "cfg_strength"])
syn2 = syn2[(syn2.asr_model == ASR) & syn2.speaker_id.isin(check.speaker_id)]
for cfg in sorted({2.0, choice["cfg_strength"]}):
    rep, _ = stages.fidelity_report(human, syn2[syn2.cfg_strength == cfg])
    print(f"check half, guidance {cfg:g}: slope {rep.retention_slope_gamma:.2f} ({rep.retention_slope_ci[0]:.2f}-{rep.retention_slope_ci[1]:.2f})")"""
        )
    )
    C.append(
        md(
            """## Bring to the next meeting
1. The sweep table and plot. Does any setting reach the target zone? What happens to native clones as guidance goes up?
2. The chosen setting and whether it held on the check half.
3. Listen to one Thai or Khmer speaker at the lowest and highest setting. What changes?

**Next meeting:** we use the chosen setting to make every speaker say the 32 voice-assistant commands."""
        )
    )
    return C


def m06():
    C = header(
        6,
        "The same command in every accent (RQ3 data)",
        "**Goal today:** make each speaker say the 32 voice-assistant commands from our benchmark: "
        "clinical, legal, financial and everyday tasks. Each domain has commands in four sound "
        'conditions: **control** (no tricky sounds), **ending clusters** ("six chest scans"), '
        '**"th" sounds** ("third allergy", "throat"), and **minimal pairs** where one sound changes '
        'the meaning ("sixteen" vs "sixty").\n\n'
        "No human dataset can do this: here the words are identical across accents, so any difference in "
        "what happens later is caused by the accent alone.",
        "about 30-40 minutes",
    )
    C.append(code(setup(extras=True)))
    C.append(md("## Settings"))
    C.append(
        code(
            """PER_GROUP = 3       # speakers per group; 3 x 8 groups x 32 commands is about 770 clips
TASK_IDS = None     # None = all 32 commands
CFG = stages.chosen_setting(RESULTS / "calibration.json")
print("guidance strength from meeting 5:", CFG)"""
        )
    )
    C.append(md("## Step 1. The commands"))
    C.append(code("""from voice.data import build_agent_task_suite
tasks = [t for t in build_agent_task_suite() if TASK_IDS is None or t.task_id in TASK_IDS]
task_df = pd.DataFrame([{"task_id": t.task_id, "domain": t.domain, "sound": t.stress_category,
                         "command": t.spoken_prompt, "expected": t.expected_call.to_dict()} for t in tasks])
display(task_df)"""))
    C.append(
        md(
            "## Step 2. Who speaks\nSpeakers with a reference clip the cloner can use, a few per group."
        )
    )
    C.append(code("""people = stages.load_dataset(DATA)
people = people[people.ref_duration_s <= 11.5]
speakers = stages.take_per_group(people, PER_GROUP, seed=6)
display(speakers.groupby("group").speaker_id.apply(list).to_frame())"""))
    C.append(md("## Step 3. Make the clips"))
    C.append(
        code("""items = speakers.merge(task_df[["task_id", "command"]], how="cross")
cloner = stages.VoiceCloner()
made = stages.clone_table(items, cloner, RESULTS / "commands.csv", root=PROJECT,
                          out_subdir=f"synth/commands/cfg{CFG:g}", text_col="command", item_col="task_id", cfg_strength=CFG)
display(made.groupby(["group", "status"]).size().unstack(fill_value=0))""")
    )
    C.append(md("## Step 4. Listen: one command, several accents"))
    C.append(
        code(
            """tid = "clin_mp_dose_sixteen" if "clin_mp_dose_sixteen" in set(made["item"]) else made["item"].iloc[0]
print(task_df.set_index("task_id").loc[tid, "command"])
for _, r in made[(made["item"] == tid) & (made.status == "ok")].groupby("group").head(1).iterrows():
    print(r.group, r.speaker_id); display(Audio(str(PROJECT / r.audio_path)))"""
        )
    )
    C.append(
        md(
            """## Bring to the next meeting
1. How many clips were made per group (Step 3 table).
2. Listen to the minimal-pair commands (`sound == "minimal_pair"`) for two groups. Write down any where *you* hear a different word than intended ("sixty" for "sixteen").
3. A guess: which sound condition will break the assistant most often, and for which groups?

**Next meeting:** a speech recognizer and an AI agent try to carry out these commands, and we count what breaks."""
        )
    )
    return C


def m07():
    C = header(
        7,
        "When do small word errors break actions? (RQ3)",
        "**Goal today:** play every command clip from meeting 6 to a voice assistant pipeline and score "
        "whether it does the right thing.\n\n"
        "1. A speech recognizer (Whisper) writes down the command.\n"
        '2. An **agent** turns the text into one tool call, e.g. `prescribe_dose(dose_mg=16, indication="blood pressure")`. '
        "We use two: a strict rule-based parser, and a small open AI model (Qwen3-4B) that reads the tool list.\n"
        '3. The call counts as a success if the tool is right, every number is exact, and every word of each expected text value appears in the answer ("witness drafts" counts for "drafts"; "tax" does not count for "tasks").\n\n'
        "We then compare two gaps to native speakers: the **word error gap** and the **task failure gap**. "
        "Their ratio is the error amplification ratio (EAR): above 1 means the few misheard words "
        "were exactly the ones that mattered.",
        "about 20-30 minutes",
    )
    C.append(code(setup(extras=False)))
    C.append(md("## Settings"))
    C.append(code("""AGENT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CFG = stages.chosen_setting(RESULTS / "calibration.json")"""))
    C.append(md("## Step 1. Transcribe the command clips"))
    C.append(code("""from voice.data import build_agent_task_suite
tasks = {t.task_id: t for t in build_agent_task_suite()}
made = pd.read_csv(RESULTS / "commands.csv")
made = made[(made.status == "ok") & (made.setting == f"cfg{CFG:g}")]
asr = stages.SpeechRecognizer("whisper")
heard = stages.transcribe_table(made, "audio_path", "text", asr, RESULTS / "asr_commands.csv", root=PROJECT,
                                key_cols=("speaker_id", "item", "setting"), keep_cols=["group", "l1_language", "is_native"])
del asr; torch.cuda.empty_cache()
heard = heard[heard.setting == f"cfg{CFG:g}"].rename(columns={"item": "task_id"})
heard["sound"] = heard.task_id.map(lambda t: tasks[t].stress_category)
heard["domain"] = heard.task_id.map(lambda t: tasks[t].domain)
heard[["speaker_id", "group", "reference", "transcript", "wer"]].head()"""))
    C.append(
        md(
            "## Step 2. Can the agents do the task from perfect text?\nBefore blaming speech, check each agent on the exact command text. Commands an agent gets wrong even from perfect text say nothing about accents, so we leave them out for that agent."
        )
    )
    C.append(code("""import json
from voice.analysis.agent_eval import deterministic_tool_parser
agent = stages.ToolAgent(list(tasks.values()), model_id=AGENT_MODEL)
ids = list(tasks)
gold = [tasks[t].spoken_prompt for t in ids]
llm_gold = stages.score_calls(tasks, ids, agent(gold))
clean = pd.DataFrame({"task_id": ids,
    "rules_ok": [r["success"] for r in stages.score_calls(tasks, ids, [deterministic_tool_parser(g) for g in gold])],
    "llm_ok": [r["success"] for r in llm_gold],
    "llm_said": [r["predicted"] for r in llm_gold],
    "expected": [json.dumps(tasks[t].expected_call.to_dict()) for t in ids]})
print("solved from perfect text: rules", clean.rules_ok.sum(), "/", len(ids), "| LLM", clean.llm_ok.sum(), "/", len(ids))
pd.set_option("display.max_colwidth", 120)
display(clean[~clean.llm_ok | ~clean.rules_ok])"""))
    C.append(md("## Step 3. Run both agents on what the recognizer heard"))
    C.append(code("""tids = heard.task_id.tolist()
rules = pd.DataFrame(stages.score_calls(tasks, tids, [deterministic_tool_parser(t) for t in heard.transcript.fillna("")])).add_prefix("rules_")
llm = pd.DataFrame(stages.score_calls(tasks, tids, agent(heard.transcript.fillna("").tolist()))).add_prefix("llm_")
res = pd.concat([heard.reset_index(drop=True), rules, llm], axis=1).merge(clean, on="task_id")
res.to_csv(RESULTS / "agent.csv", index=False)
res[["group", "reference", "transcript", "rules_success", "llm_success"]].head(8)"""))
    C.append(md("## Step 4. Success by group and by sound condition"))
    C.append(
        code(
            """ok_llm = res[res.llm_ok]
display(ok_llm.pivot_table(index="group", columns="sound", values="llm_success", aggfunc="mean").round(2))
display(res[res.rules_ok].groupby("group").rules_success.mean().round(2).to_frame("rules success"))"""
        )
    )
    C.append(
        md(
            "## Step 5. Error amplification\n`wer_gap_pts`: how many more words were misheard than for native speakers. `failure_gap_pts`: how many more commands failed. EAR above 1: failures grow faster than word errors."
        )
    )
    C.append(
        code(
            """print("LLM agent"); display(stages.amplification_table(ok_llm, success_col="llm_success"))
print("Rule parser"); display(stages.amplification_table(res[res.rules_ok], success_col="rules_success"))"""
        )
    )
    C.append(md("## Step 6. Look at real failures"))
    C.append(
        code(
            """fails = ok_llm[~ok_llm.llm_success & ~ok_llm.is_native]
for _, r in fails.sample(min(6, len(fails)), random_state=0).iterrows():
    print(f"[{r.group} | {r.sound}] said: {r.reference}\\n   heard: {r.transcript}\\n   agent: {r.llm_predicted}\\n   expected: {tasks[r.task_id].expected_call.to_dict()}\\n")"""
        )
    )
    C.append(md("""## Bring to the next meeting
1. The Step 4 table: which sound condition fails most, and for which groups?
2. The EAR table for the LLM agent. Where is EAR above 1?
3. Three failures from Step 6 you find most worrying (think: wrong medication dose, wrong amount of money), and the sound behind each.
4. Do the rule parser and the LLM agent fail on the same commands? Which is more robust to misheard words?

**Next:** we write these results into the paper together."""))
    return C


def write(n: int, cells: list) -> None:
    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
    )
    nbf.write(nb, HERE / f"m0{n}_{SLUGS[n]}.ipynb")


if __name__ == "__main__":
    for n, f in [(2, m02), (3, m03), (4, m04), (5, m05), (6, m06), (7, m07)]:
        write(n, f())
    print("wrote m02-m07")
