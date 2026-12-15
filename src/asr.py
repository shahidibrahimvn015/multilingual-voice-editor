"""Dual-engine ASR for Colab T4: faster-whisper (auto) + AI4Bharat IndicConformer (language lock)."""

from __future__ import annotations

import ctypes
import gc
import glob
import os
from dataclasses import dataclass

import numpy as np
import torch

SAMPLE_RATE = 16_000
SUPPORTED_LANGS: tuple[str, ...] = ("en", "hi", "gu", "ml")
INDIC_LANGS: frozenset[str] = frozenset({"hi", "gu", "ml"})
SILENCE_RMS = 0.003  # below this the clip is treated as silence
INDIC_MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"


SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "ml": (0x0D00, 0x0D7F),  # Malayalam
}


def script_matches(text: str, language: str) -> bool:
    """True if most letters in `text` belong to the native script of `language`."""
    if language == "en":
        letters = [c for c in text if c.isalpha()]
        return not letters or sum(c.isascii() for c in letters) / len(letters) > 0.8
    lo, hi = SCRIPT_RANGES[language]
    letters = [c for c in text if c.isalpha()]
    return not letters or sum(lo <= ord(c) <= hi for c in letters) / len(letters) > 0.6


def _preload_cuda12_libs() -> None:
    """Make pip-installed CUDA 12 libs (cuBLAS, cuDNN 9) visible to CTranslate2.

    Needed on hosts (e.g. Kaggle) whose system CUDA lacks libcublas.so.12.
    Install them with: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
    """
    try:
        import nvidia  # namespace package
    except ImportError:
        return
    patterns = ("libcublasLt.so.12*", "libcublas.so.12*", "libcudnn.so.9*")
    for root in list(getattr(nvidia, "__path__", [])):
        for pat in patterns:
            for path in sorted(glob.glob(os.path.join(root, "*", "lib", pat))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


@dataclass
class ASRResult:
    text: str
    language: str  # one of SUPPORTED_LANGS, or "" if nothing was heard
    engine: str  # "whisper" | "indic-conformer" | "none"
    note: str = ""  # e.g. why a fallback happened


class ColabASREngine:
    """Lazy-loading ASR engine. Models are only loaded when first needed."""

    def __init__(
        self,
        whisper_size: str = "large-v3",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.whisper_size = whisper_size
        self._whisper = None
        self._indic = None

    # ------------------------------------------------------------------ audio
    @staticmethod
    def load_audio(path: str) -> np.ndarray:
        """Load any audio file as 16 kHz mono float32 in [-1, 1]."""
        try:
            import soundfile as sf

            data, sr = sf.read(path, dtype="float32", always_2d=True)
            wav = torch.from_numpy(data.mean(axis=1))
        except Exception:
            import torchaudio

            tensor, sr = torchaudio.load(path)
            wav = tensor.mean(dim=0)
        if sr != SAMPLE_RATE:
            import torchaudio.functional as AF

            wav = AF.resample(wav, sr, SAMPLE_RATE)
        audio = wav.numpy().astype(np.float32)
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio

    @staticmethod
    def is_silent(audio: np.ndarray) -> bool:
        if audio.size < SAMPLE_RATE * 0.2:  # < 200 ms
            return True
        return float(np.sqrt(np.mean(np.square(audio)))) < SILENCE_RMS

    # ----------------------------------------------------------------- loading
    def load_whisper(self) -> None:
        if self._whisper is not None:
            return
        if self.device == "cuda":
            _preload_cuda12_libs()
        from faster_whisper import WhisperModel

        compute = "float16" if self.device == "cuda" else "int8"
        self._whisper = WhisperModel(self.whisper_size, device=self.device, compute_type=compute)

    def load_indic(self) -> None:
        if self._indic is not None:
            return
        from transformers import AutoModel

        model = AutoModel.from_pretrained(INDIC_MODEL_ID, trust_remote_code=True)
        self._indic = model.to(self.device).eval()

    # --------------------------------------------------------------- inference
    def _whisper_transcribe(self, audio: np.ndarray, language: str | None) -> ASRResult:
        self.load_whisper()
        assert self._whisper is not None
        if language is None:
            # faster-whisper cannot restrict candidates natively, so pick the best
            # of the allowed languages from the full probability list.
            _, _, probs = self._whisper.detect_language(audio, vad_filter=True)
            allowed = [(code, p) for code, p in probs if code in SUPPORTED_LANGS]
            language = max(allowed, key=lambda x: x[1])[0] if allowed else "en"
        segments, _ = self._whisper.transcribe(
            audio,
            language=language,
            task="transcribe",
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return ASRResult(text=text, language=language if text else "", engine="whisper")

    def _indic_transcribe(self, audio: np.ndarray, language: str) -> ASRResult:
        self.load_indic()
        assert self._indic is not None
        wav = torch.from_numpy(audio).unsqueeze(0).to(self.device)  # (1, T) mono 16 kHz
        with torch.inference_mode():
            out = self._indic(wav, language, "ctc")
        text = (out[0] if isinstance(out, (list, tuple)) else out)
        text = str(text).strip()
        return ASRResult(text=text, language=language if text else "", engine="indic-conformer")

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        """Transcribe a file. `language=None` -> auto-detect among en/hi/gu/ml.

        Hindi/Gujarati/Malayalam lock uses IndicConformer; English lock uses Whisper.
        """
        if language is not None and language not in SUPPORTED_LANGS + ("hinglish",):
            raise ValueError(f"Unsupported language: {language}")
        audio = self.load_audio(audio_path)
        if self.is_silent(audio):
            return ASRResult("", "", "none")
        if language == "hinglish":
            # Whisper in Hindi mode copes best with code-mixed speech; the editor LLM
            # then rewrites the text into Roman-script Hinglish.
            try:
                with torch.inference_mode():
                    res = self._whisper_transcribe(audio, "hi")
            finally:
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            if res.text:
                res.language = "hinglish"
            return res
        try:
            with torch.inference_mode():
                if language in INDIC_LANGS:
                    try:
                        return self._indic_transcribe(audio, language)
                    except Exception as exc:  # gated/missing model -> degrade gracefully
                        msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                        print(f"[asr] IndicConformer failed ({msg}); falling back to Whisper.")
                        fb = self._whisper_transcribe(audio, language)
                        fb.note = f"IndicConformer FAILED -> Whisper fallback, result unreliable. {msg}"
                        return fb
                result = self._whisper_transcribe(audio, language)
                if (language is None and result.language in INDIC_LANGS
                        and not script_matches(result.text, result.language)):
                    # Whisper emitted the wrong script (common for Malayalam): retry with Indic model.
                    try:
                        return self._indic_transcribe(audio, result.language)
                    except Exception as exc:
                        print(f"[asr] script mismatch and IndicConformer failed: {exc}")
                return result
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def unload(self) -> None:
        self._whisper = None
        self._indic = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
