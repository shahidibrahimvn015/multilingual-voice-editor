"""Gradio UI. Run: python app.py (share=True gives a public URL so the browser mic works in Colab)."""

from __future__ import annotations

import os

import gradio as gr

from src.pipeline import VoiceAssistantPipeline

LANGUAGES = [
    "Auto (Whisper large-v3)",
    "English (en)",
    "Hindi (hi)",
    "Gujarati (gu)",
    "Malayalam (ml)",
    "Hinglish (hinglish)",
]

pipeline = VoiceAssistantPipeline()


def on_audio(audio_path: str | None, language_mode: str, transcript: str):
    """Returns: raw, language, action, transcript, status, cleared-audio."""
    try:
        r = pipeline.process_audio(audio_path, language_mode, transcript)
        return r.raw_text, r.language, r.action, r.transcript, r.status, None
    except Exception as exc:  # keep the live session alive
        return "", "", "-", transcript or "", f"Error: {exc}", None


def on_undo(transcript: str):
    pipeline.editor.set_transcript(transcript or "")
    # set_transcript pushed the manual edit; undo restores the previous state
    return pipeline.undo(), "Undid last edit."


def on_clear():
    pipeline.reset()
    return "", "", "", "-", "Cleared.", None


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Multilingual Voice Editing Assistant") as demo:
        gr.Markdown("## 🎙️ Multilingual Voice Transcription & Live Voice Editing\n"
                    "Record, then stop to submit. Dictate to append; say things like "
                    "*“change X to Y”* or *“delete the last sentence”* to edit.")
        with gr.Row():
            lang = gr.Dropdown(LANGUAGES, value=LANGUAGES[0], label="Language")
            mic = gr.Audio(sources=["microphone"], type="filepath", label="Push-to-Talk")
        with gr.Row():
            raw = gr.Textbox(label="Raw ASR Output", interactive=False)
            det = gr.Textbox(label="Detected Language", interactive=False)
            act = gr.Textbox(label="Action (APPEND / EDIT)", interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        transcript = gr.Textbox(label="Live Transcript", lines=12, interactive=True)
        with gr.Row():
            undo_btn = gr.Button("Undo Last Edit")
            clear_btn = gr.Button("Clear All", variant="stop")

        mic.stop_recording(on_audio, [mic, lang, transcript],
                           [raw, det, act, transcript, status, mic])
        undo_btn.click(on_undo, [transcript], [transcript, status])
        clear_btn.click(on_clear, None, [transcript, raw, det, act, status, mic])
    return demo


if __name__ == "__main__":
    print("Loading models (first run downloads several GB)...")
    pipeline.preload()
    # Public gradio.live link only when GRADIO_SHARE=1 (Colab/Kaggle). Default: local only.
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    port = int(os.environ.get("PORT", "7860"))
    build_ui().queue().launch(share=share, server_name="127.0.0.1", server_port=port, debug=True)
