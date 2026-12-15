"""LLM-driven contextual transcript editor (Qwen2.5-7B-Instruct, 4-bit NF4)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import torch

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

LANG_NAMES = {
    "en": "English", "hi": "Hindi", "gu": "Gujarati", "ml": "Malayalam",
    "hinglish": "Hinglish",
}

SYSTEM_PROMPT = """You are the editing engine of a live voice-dictation app.
Input (JSON): current_transcript, language (language of the speech), new_utterance.
Decide the intent of new_utterance:
- "append": ordinary dictation. Remove filler words and stutters (um, uh, like, अं, ഉം...) and append it naturally to current_transcript.
- "edit": a command to change the existing text (change X to Y, no actually make that 6 PM, delete the last sentence, rewrite more formally, or the same kind of command spoken in Hindi, Gujarati or Malayalam). Apply it and return the FULL updated transcript.
Rules:
- Always write text in the native script of its language: English->Latin, Hindi->Devanagari, Gujarati->Gujarati script, Malayalam->Malayalam script. Never transliterate into Latin.
- An edit command may be given in English while the transcript is in another language; keep the transcript's own language and script, translating inserted words into it if needed.
- Hinglish is the exception: it is Hindi mixed with English written entirely in ROMAN script (e.g. "kal meeting 6 baje hai"). The input text may arrive in Devanagari; rewrite it in natural Roman-script Hinglish, keeping English words with normal English spelling. Edit commands may also be Hinglish (e.g. "isko 6 baje kar do", "last wala sentence delete karo").
- Never include the edit command itself in the transcript.
- Return ONLY a JSON object: {"intent": "append" | "edit", "transcript": "<full updated transcript>"}"""


def _ex(current: str, lang: str, utt: str, intent: str, out: str) -> list[dict[str, str]]:
    user = json.dumps(
        {"current_transcript": current, "language": LANG_NAMES[lang], "new_utterance": utt},
        ensure_ascii=False,
    )
    asst = json.dumps({"intent": intent, "transcript": out}, ensure_ascii=False)
    return [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]


FEW_SHOT: list[dict[str, str]] = [
    *_ex("", "en", "um so the meeting is uh at 5 PM tomorrow", "append",
         "The meeting is at 5 PM tomorrow."),
    *_ex("The meeting is at 5 PM tomorrow.", "en", "no actually make that 6 PM", "edit",
         "The meeting is at 6 PM tomorrow."),
    *_ex("Call John. Buy milk. Send the report.", "en", "delete the last sentence", "edit",
         "Call John. Buy milk."),
    *_ex("", "hi", "मैं मैं कल दिल्ली जा रहा हूँ", "append", "मैं कल दिल्ली जा रहा हूँ।"),
    *_ex("मैं कल दिल्ली जा रहा हूँ।", "hi", "दिल्ली को बदलकर मुंबई कर दो", "edit",
         "मैं कल मुंबई जा रहा हूँ।"),
    *_ex("મારું નામ રાજ છે.", "gu", "હું અમદાવાદમાં રહું છું", "append",
         "મારું નામ રાજ છે. હું અમદાવાદમાં રહું છું."),
    *_ex("હું કાલે અમદાવાદ જઈશ.", "en", "change Ahmedabad to Surat", "edit", "હું કાલે સુરત જઈશ."),
    *_ex("ഞാൻ നാളെ കൊച്ചിയിൽ പോകും.", "ml", "അവസാനത്തെ വാചകം ഒഴിവാക്കൂ", "edit", ""),
    *_ex("", "ml", "ഉം ഇന്ന് നല്ല മഴയാണ്", "append", "ഇന്ന് നല്ല മഴയാണ്."),
    *_ex("", "hinglish", "मैं कल ऑफिस में मीटिंग के लिए जा रहा हूँ", "append",
         "Main kal office mein meeting ke liye ja raha hoon."),
    *_ex("Main kal office mein meeting ke liye ja raha hoon.", "hinglish",
         "nahi meeting ko presentation kar do", "edit",
         "Main kal office mein presentation ke liye ja raha hoon."),
    *_ex("Aaj mausam accha hai. Hum bahar chalenge.", "hinglish",
         "last wala sentence delete karo", "edit", "Aaj mausam accha hai."),
]


@dataclass
class EditResult:
    intent: str  # "append" | "edit"
    transcript: str
    parsed_ok: bool  # False when the fallback path was used


def _join(current: str, addition: str) -> str:
    return f"{current.rstrip()} {addition.strip()}".strip() if current.strip() else addition.strip()


def parse_llm_output(raw: str) -> tuple[str, str] | None:
    """Extract (intent, transcript) from possibly malformed LLM output, else None."""
    text = re.sub(r"```(?:json)?", "", raw).strip()
    candidates = [text] + re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "transcript" in obj and isinstance(obj["transcript"], str):
                intent = str(obj.get("intent", "append")).lower()
                return ("edit" if intent == "edit" else "append"), obj["transcript"]
        except (json.JSONDecodeError, ValueError):
            continue
    # Regex field extraction for broken JSON (trailing commas, stray text, ...).
    m_t = re.search(r'"transcript"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.DOTALL)
    if m_t:
        m_i = re.search(r'"intent"\s*:\s*"(append|edit)"', text, flags=re.IGNORECASE)
        try:
            transcript = json.loads(f'"{m_t.group(1)}"')
        except json.JSONDecodeError:
            transcript = m_t.group(1)
        return (m_i.group(1).lower() if m_i else "append"), transcript
    return None


class TranscriptEditor:
    """Holds the running transcript + undo stack and asks the LLM how to update it."""

    def __init__(self, model_id: str = MODEL_ID, max_new_tokens: int = 768) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.transcript: str = ""
        self.history: list[str] = []
        self._model = None
        self._tok = None

    # ----------------------------------------------------------------- model
    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
        )
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, quantization_config=bnb, device_map="auto"
        ).eval()

    def _generate(self, current: str, language: str, utterance: str) -> str:
        self.load()
        assert self._model is not None and self._tok is not None
        user = json.dumps(
            {"current_transcript": current, "language": language, "new_utterance": utterance},
            ensure_ascii=False,
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT,
                    {"role": "user", "content": user}]
        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = self._tok(prompt, return_tensors="pt").input_ids.to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(
                ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self._tok.eos_token_id,
            )
        text = self._tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        del ids, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return text

    # ------------------------------------------------------------------- API
    def apply(self, utterance: str, language: str) -> EditResult:
        """Process a new utterance, update the transcript and push undo history."""
        utterance = utterance.strip()
        if not utterance:
            return EditResult("append", self.transcript, True)
        try:
            raw = self._generate(self.transcript, LANG_NAMES.get(language, language), utterance)
            parsed = parse_llm_output(raw)
            if parsed is None:
                print(f"[editor] could not parse LLM output: {raw!r}")
        except Exception as exc:  # never break a live session
            import traceback
            traceback.print_exc()
            print(f"[editor] generation failed: {exc}")
            parsed = None
        if parsed is None:
            result = EditResult("append", _join(self.transcript, utterance), False)
        else:
            result = EditResult(parsed[0], parsed[1].strip(), True)
        self.history.append(self.transcript)
        self.transcript = result.transcript
        return result

    def set_transcript(self, text: str) -> None:
        """Sync a manual edit made in the UI (pushes undo state if it changed)."""
        if text != self.transcript:
            self.history.append(self.transcript)
            self.transcript = text

    def undo(self) -> str:
        if self.history:
            self.transcript = self.history.pop()
        return self.transcript

    def reset(self) -> None:
        self.transcript = ""
        self.history.clear()
