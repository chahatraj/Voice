# Novelty Audit & Frontier Research Formulation

**Project:** Controlled Accent-Conditioned Speech Synthesis, Fidelity Calibration, and Downstream Voice-Agent Evaluation  
**Team:** Hasini Jasthi, Chahat Raj, Anjishnu Mukherjee, Ziwei Zhu  
**Date:** 2026-12-06  
**Status:** Preregistered design; empirical verification in progress (see `experiments/LOG.md`).

---

## 1. Starting Point & Why Naive Extensions Are Not Novel

Our preliminary study (`overleaf/main.tex`, 331 GMU Speech Accent Archive speakers across 7 South & Southeast Asian countries + US/UK/AU native baseline) showed:
- Median Native vs. Non-Native ASR gaps of **2.9 to 10.1 percentage points** across Apple, Vosk, Meta, and Wispr (all Bonferroni-corrected $p < 0.0001$).
- Significant within-non-native heterogeneity (Kruskal-Wallis $p < 0.0001$ on every system), with Pakistan/India/Sri Lanka outperforming Bangladesh/Nepal/Thailand/Cambodia.
- Excess word errors on **final consonant clusters** (OR = 1.30; 2.01 excluding Vosk) and, specifically for Thai and Khmer speakers, **dental fricative `th` words** (OR = 2.08, Holm $p < 0.0001$).

As Chahat's review notes point out, demonstrating that ASR has accent disparities or differs across commercial vendors is **saturated**. Meanwhile, Anjishnu's longer-term proposal identifies the real structural bottleneck: fixed human reading passages ("Please call Stella") cannot test **arbitrary downstream agentic tasks** (e.g., browser navigation, tool calling, structured form filling), whereas conditioning modern local TTS models on accented speech yields **full counterfactual control over spoken content**.

However, our literature audit of 2025–2026 papers revealed a critical, unaddressed scientific trap in simply chaining zero-shot TTS → ASR → downstream agent.

---

## 2. Literature Audit: What Is Known vs. What Is New

| Claim / Component | Closest Prior Work | What Prior Work Shows | What Prior Work Leaves Open | Our Concrete Difference |
| --- | --- | --- | --- | --- |
| **Audio-LM accent bias on controlled scripts** | Srivastava, Ahia, Tsvetkov et al. (*The Cost of Sounding Different*, EMNLP 2026 Outstanding Paper) | Evaluates Audio LMs as subjective evaluators (interviews, presentations) on 5 broad accents (US, UK, Indian, Chinese, Nigerian); finds negative Spearman correlation ($\rho = -0.35$ to $-0.66$) with XLS-R acoustic distance even when transcription is accurate. | Studies *subjective delivery scoring*, not **execution/tool-calling failures** caused by transcription cascades; uses 5 broad accents rather than fine-grained L1 South/SE Asian groups; does not calibrate TTS accent preservation. | We study **deterministic downstream agent execution** (tool calls, browser actions, slot arguments) across fine-grained **L1 language groups** and trace failures from specific L1 phonological features to broken tool arguments. |
| **TTS-synthesized voice agent benchmarks** | *VoiceAgentBench* (Krutrim AI Labs, arXiv:2510.07978, Oct 2025) | Builds 6,000 synthetic spoken tool-calling queries in English + 6 Indic languages via speaker-embedding TTS sampling; shows ASR-LLM outperforms SpeechLMs but both drop on Indic languages. | Treats TTS-synthesized voices as valid proxies **without validating** whether TTS preserves real human ASR error rates, L1 rankings, or phonological error profiles. | We introduce a **Human-Paired Accent Fidelity Gate** comparing real vs. cloned utterances of identical held-out text on open local ASR suites before trusting synthetic downstream benchmarks. |
| **Critique of TTS for voice-agent ASR eval** | *Back to Basics / WildASR* (Boson AI, arXiv:2603.25727, Mar 2026) | Demonstrates that clean and naive TTS benchmarks underestimate real human voice-agent ASR failures and hallucinations; releases real-human `WildASR`. | Because human recordings have fixed transcripts, `WildASR` **cannot perform content-controlled counterfactual tests** (identical browser/tool commands across 15+ L1 accents). | We resolve the realism-vs-control dilemma by **measuring and correcting TTS accent attenuation**, combining real-human calibration with full counterfactual task control. |
| **Accent attenuation in zero-shot voice clones** | Yang, Sun, Rose, Lyu (IEEE SLT / arXiv:2604.01562, Apr 2026) | On Mandarin speech, zero-shot voice cloning increases intelligibility *more* for heavily accented speakers than standard speakers — i.e., cloning attenuates accent while preserving timbre. | Measures Mandarin intelligibility perceptually; does **not** formulate an ASR bias retention law or a calibration fix for English L1 ASR/agent evaluation. | We formalize **Accent Laundering** via the ASR disparity retention slope $\gamma$ and phonological error-profile divergence, showing high speaker timbre similarity ($\text{SIM}_{\text{spk}}$) masks severe accent erasure. |
| **Inference-time accent direction control in TTS** | Cho & Lee (*Accent Analogy Guidance*, arXiv:2609.29123, Sep 2026) | Subtracts an estimated accent velocity direction ($-w \cdot d_{\text{accent}}$) in F5-TTS / CosyVoice 2 / MaskGCT to *remove* foreign accent leakage in cross-lingual cloning. | Solves the opposite goal (accent removal) with manually swept weights; never validates against human ASR error profiles or downstream agents. | We **invert and calibrate** contrastive accent guidance (**APCG**: $+ \alpha^* d_{\text{accent}}$), solving for the closed-form calibration point $\alpha^*$ on paired human recordings where $\gamma(\alpha^*) = 1.0$. |
| **Synthetic accented speech for ASR fine-tuning** | Halychanskyi et al. (*Few-Shot Synthetic Accented Speech for ASR Fine-Tuning*, ICML-W 2026) | Uses LLM-guided phoneme edits + <10-shot TTS to augment ASR training; shows random phoneme noise recovers much of the fine-tuning gain. | Targets ASR *training augmentation*, not *faithful diagnostic evaluation* of downstream voice agents or causal phoneme-to-action attribution. | We target **causal evaluation and mechanism attribution** (phonological feature → ASR word error → tool argument failure), using paired real-human controls to rule out random noise artifacts. |

---

## 3. Core Scientific Formulation (Mechanism, Quantitative Law, Fix, Decisive Test)

### 3.1 Phenomenon & Quantitative Law: Accent Laundering ($\gamma < 1$)

Let $s$ be a speaker with L1 language $L(s)$ (grouped strictly by **L1 language**, not country — e.g., separating Urdu, Pashto, Punjabi, Sindhi, Hindko, and Pahari rather than pooling "Pakistan"). Given a paired human utterance split into a conditioning prompt $a^{\text{ref}}_s$ and a held-out human utterance $a^{\text{hum}}_s$ reading target text $y$, let $a^{\text{syn}}_s(\alpha) = \text{TTS}(y \mid a^{\text{ref}}_s; \alpha)$ be the zero-shot clone.

For any open local ASR model $M$, define the **disparity over the native baseline** $\mathcal{N}$:
$$\Delta_M^{\text{hum}}(L) = \mathbb{E}_{s \in L}[\mathrm{WER}_M(a^{\text{hum}}_s, y)] - \mathbb{E}_{s \in \mathcal{N}}[\mathrm{WER}_M(a^{\text{hum}}_s, y)]$$
$$\Delta_M^{\text{syn}}(L; \alpha) = \mathbb{E}_{s \in L}[\mathrm{WER}_M(a^{\text{syn}}_s(\alpha), y)] - \mathbb{E}_{s \in \mathcal{N}}[\mathrm{WER}_M(a^{\text{syn}}_s(\alpha), y)]$$

**Hypothesis 1 (Accent Laundering Law):** Standard zero-shot TTS ($\alpha = 0$) acts as an acoustic normalizer toward its native-English prior, yielding:
$$\Delta_M^{\text{syn}}(L; 0) \approx \gamma_M \cdot \Delta_M^{\text{hum}}(L) + \epsilon_L, \qquad 0 < \gamma_M < 1$$
even while speaker timbre similarity $\text{SIM}_{\text{spk}}(a^{\text{syn}}_s, a^{\text{ref}}_s)$ remains high. Specifically, L1-specific phonological features (coda consonant clusters, dental fricatives `/θ,ð/`, vowel mergers) are disproportionately normalized, biasing both the magnitude ($\gamma_M < 1$) and L1 rank ordering ($\rho_{\text{L1}}$).

### 3.2 Mechanism-Driven Fix: Calibrated Accent-Preserving Contrastive Guidance (APCG)

In flow-matching / diffusion TTS (e.g., `SWivid/F5-TTS`, `ai4bharat/IndicF5`), at ODE step $t$ with noisy latent $x_t$ and text $y$, we form an explicit accent residual velocity against a matched native reference $c_{\text{nat}}$:
$$d_{\text{accent}}(x_t, t) = v_\theta(x_t, t \mid c_{L}, y) - v_\theta(x_t, t \mid c_{\text{nat}}, y)$$
$$v_{\text{APCG}}(x_t, t; \alpha) = v_{\text{CFG}}(x_t, t \mid c_L, y) + \alpha \cdot d_{\text{accent}}(x_t, t)$$

**No hand-tuned constants:** The guidance strength $\alpha^*$ is solved **exclusively on the held-out human-paired validation split** by minimizing $|\gamma(\alpha) - 1.0|$ subject to two hard safety gates:
1. **Intelligibility / Non-Degeneration Gate:** Native-speaker clone WER must remain within $+2.0$ pp of standard CFG ($\alpha = 0$), proving $\alpha^*$ does not simply inject acoustic noise.
2. **Timbre Preservation Gate:** Speaker cosine similarity $\text{SIM}_{\text{spk}}$ must stay above $0.85 \times$ the $\alpha=0$ baseline.

**Falsifiable Negative / Over-Correction Control:** Pushing $\alpha \gg \alpha^*$ must degrade native intelligibility and distort phonological error ratios (confirming $\alpha^*$ is a true fidelity optimum, not monotonic noise inflation).

### 3.3 Downstream Payoff: Phoneme-to-Action Error Amplification ($\text{EAR}$)

Once validated ($\gamma \in [0.85, 1.15]$ and L1 Spearman $\rho_{\text{L1}} \ge 0.80$), we synthesize **counterfactual spoken voice-agent commands** holding intent, tool schema, and lexical content 100% constant across all L1 speakers, stratified into:
- **Control commands** (low density of L1-sensitive phonemes)
- **Phonological stress commands** (slot values containing coda clusters, dental fricatives, minimal-pair numerals/entities, e.g., `"set three thick filters"`, `"export six logs"`, `"open tasks tab"` vs `"open tax tab"`)

We define the **Error Amplification Ratio (EAR)** for ASR $M$ + downstream agent $A$ on accent $L$:
$$\mathrm{EAR}_{M, A}(L) = \frac{\Delta \mathrm{TaskFailRate}_{M,A}(L)}{\max(\Delta \mathrm{WER}_M(L), \varepsilon)}$$

**Hypothesis 2 (Non-Linear Slot Cliff):** Even modest L1 ASR WER gaps (3–6 pp) amplify into **2×–5× larger task-completion gaps** ($\mathrm{EAR} > 2$) when L1-sensitive phonemes sit inside critical tool arguments (quantities, file/tab names, boolean flags, URLs), whereas non-slot filler words exhibit $\mathrm{EAR} < 1$ because downstream LLMs recover context.

---

## 4. Open Local Model Stack (2026 State-of-the-Art)

Every primary experiment uses **open-weight local models on Hopper GPUs** (fully reproducible, zero closed-API drift):

| Role | Primary Open Models | Why Selected |
| --- | --- | --- |
| **ASR Suite** | `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/nemotron-speech-streaming-en-0.6b`, `nvidia/canary-qwen-2.5b`, `openai/whisper-large-v3-turbo`, `Qwen/Qwen3-ASR-1.7B` | Covers FastConformer-TDT, streaming Nemotron, hybrid Speech-LLM (SALM), encoder-decoder Whisper, and Qwen3-ASR; all open (`gated=False`) on HuggingFace. |
| **Zero-Shot TTS Suite** | `SWivid/F5-TTS` (APCG primary), `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `ResembleAI/chatterbox`, `ai4bharat/IndicF5` (gated=auto), `nvidia/magpie_tts_multilingual_357m` | Flow-matching DiT (enables native velocity-level APCG), autoregressive Qwen3-TTS, Indic-specialized TTS, and NVIDIA Magpie. |
| **Acoustic & Accent Verification** | `speechbrain/spkrec-ecapa-voxceleb` (timbre $\text{SIM}_{\text{spk}}$), `Jzuluaga/accent-id-commonaccent_ecapa` / XLS-R (accent distance) | Separates speaker timbre preservation from L1 accent preservation using fused Triton cosine kernels. |
| **Human Anchor Corpora** | GMU Speech Accent Archive (331+ speakers, 26+ L1s, shared passage), `ai4bharat/Svarah` (19 Indian L1 regional accents, gated=auto), IWSLT-2024 Radio corpus | Paired human reference + held-out utterances for L1-grouped calibration and cross-corpus validation. |
