"""Glue: ASR -> contextual editor."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .asr import ColabASREngine
from .editor import TranscriptEditor


@dataclass
class PipelineResult:
    raw_text: str
    language: str
    action: str  # "APPEND" | "EDIT" | "-"
    transcript: str
    status: str


def parse_language_mode(mode: str | None) -> str | None:
    """'Hindi (hi)' -> 'hi'; 'Auto (...)' or None -> None."""
    if not mode:
        return None
    m = re.search(r"\((en|hi|gu|ml|hinglish)\)\s*$", mode)
    return m.group(1) if m else None


class VoiceAssistantPipeline:
    def __init__(self, asr: ColabASREngine | None = None, editor: TranscriptEditor | None = None):
        self.asr = asr or ColabASREngine()
        self.editor = editor or TranscriptEditor()

    @property
    def transcript(self) -> str:
        return self.editor.transcript

    def preload(self) -> None:
        self.asr.load_whisper()
        self.editor.load()

    def process_audio(
        self, audio_path: str | None, language_mode: str | None = None,
        current_transcript: str | None = None,
    ) -> PipelineResult:
        if current_transcript is not None:
            self.editor.set_transcript(current_transcript)  # honour manual UI edits
        if not audio_path:
            return PipelineResult("", "", "-", self.transcript, "No audio received.")
        try:
            asr = self.asr.transcribe(audio_path, parse_language_mode(language_mode))
        except Exception as exc:
            return PipelineResult("", "", "-", self.transcript, f"ASR error: {exc}")
        if not asr.text:
            return PipelineResult("", "", "-", self.transcript, "No speech detected.")
        res = self.editor.apply(asr.text, asr.language)
        note = "" if res.parsed_ok else " (LLM output malformed; appended raw text)"
        if asr.note:
            note += f" [{asr.note}]"
        return PipelineResult(asr.text, asr.language, res.intent.upper(), res.transcript,
                              f"OK via {asr.engine}{note}")

    def undo(self) -> str:
        return self.editor.undo()

    def reset(self) -> None:
        self.editor.reset()
