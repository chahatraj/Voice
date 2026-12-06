"""Speaker timbre and accent acoustic distance extractors backed by Triton cosine kernels."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from voice.data.corpora import load_audio_mono
from voice.kernels import (
    batched_cosine_similarity,
    build_mel_filterbank,
    power_to_log_mel,
    rms_normalize_and_limit,
)


class AcousticEmbeddingVerifier:
    """Computes speaker timbre similarity and native acoustic distance.

    Uses SpeechBrain ECAPA-TDNN when ``backend='ecapa'`` is installed, or a fast
    Triton-accelerated log-Mel spectral statistics embedding (``backend='spectral'``)
    for lightweight GPU/CPU verification without extra hub downloads.
    """

    def __init__(
        self,
        backend: str = "spectral",
        device: str | torch.device = "cpu",
        use_triton: bool = True,
    ) -> None:
        self.backend = backend
        self.device = torch.device(device)
        self.use_triton = use_triton
        self._fb = build_mel_filterbank(
            sample_rate=16000, n_fft=400, n_mels=80, device=self.device
        )
        self._window = torch.hann_window(400, device=self.device)
        self._ecapa = None

    def _ensure_ecapa(self) -> None:
        if self._ecapa is not None:
            return
        from speechbrain.inference.speaker import EncoderClassifier

        self._ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": str(self.device)},
        )

    @torch.inference_mode()
    def extract_embeddings(self, audio_paths: Sequence[str | Path]) -> torch.Tensor:
        """Extracts ``[N, D]`` acoustic embeddings for a sequence of audio files."""
        embs: list[torch.Tensor] = []
        if self.backend == "ecapa":
            self._ensure_ecapa()
            assert self._ecapa is not None
            for path in audio_paths:
                wav, _ = load_audio_mono(path, target_sr=16000)
                wav = rms_normalize_and_limit(
                    wav.to(self.device), use_triton=self.use_triton
                ).unsqueeze(0)
                vec = self._ecapa.encode_batch(wav).squeeze()
                embs.append(vec.to(torch.float32))
            return torch.stack(embs, dim=0)

        for path in audio_paths:
            wav, _ = load_audio_mono(path, target_sr=16000)
            wav = rms_normalize_and_limit(
                wav.to(self.device), use_triton=self.use_triton
            )
            stft = torch.stft(
                wav,
                n_fft=400,
                hop_length=160,
                win_length=400,
                window=self._window,
                return_complex=True,
            )
            power = (stft.real**2 + stft.imag**2).unsqueeze(0)  # [1, F, T]
            log_mel = power_to_log_mel(
                power, self._fb, use_triton=self.use_triton
            ).squeeze(
                0
            )  # [M, T]
            mean_vec = log_mel.mean(dim=-1)
            std_vec = log_mel.std(dim=-1, unbiased=False)
            embs.append(torch.cat([mean_vec, std_vec], dim=0))
        return torch.stack(embs, dim=0)

    def pairwise_timbre_similarity(
        self,
        ref_paths: Sequence[str | Path],
        syn_paths: Sequence[str | Path],
    ) -> list[float]:
        """Returns paired cosine similarity ``SIM_spk(ref_i, syn_i)`` via Triton kernel."""
        emb_ref = self.extract_embeddings(ref_paths)
        emb_syn = self.extract_embeddings(syn_paths)
        sim_matrix = batched_cosine_similarity(
            emb_ref, emb_syn, use_triton=self.use_triton
        )
        return [float(sim_matrix[i, i].item()) for i in range(len(ref_paths))]
