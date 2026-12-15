# Multilingual Voice Transcription & Live Voice Editing (Colab T4)

English, Hindi, Gujarati, Malayalam and Hinglish dictation with contextual voice editing
(no wake word). Each push-to-talk clip is transcribed, then Qwen2.5-7B-Instruct (4-bit)
decides whether it is dictation (append) or an edit command ("change X to Y",
"delete the last sentence", ...), in any of the four languages, keeping native scripts.

- **Auto mode:** faster-whisper `large-v3` (fp16), language restricted to en/hi/gu/ml.
- **Language lock (hi/gu/ml):** `ai4bharat/indic-conformer-600m-multilingual` (CTC).
  Falls back to Whisper if it fails to load (e.g. gated access).
- Peak VRAM is roughly 9–10 GB or less on a T4.

## Run on Colab
1. Push this folder to GitHub:
   ```bash
   git init && git add . && git commit -m "Voice assistant"
   git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main
   ```
2. Open `notebooks/run_on_colab.ipynb` in Colab (File → Open → GitHub), set runtime to **T4 GPU**.
3. Edit the clone URL in cell 2, then run all cells. Open the `gradio.live` link and allow the mic.

First launch downloads several GB of weights. The `Live Transcript` box is editable; manual
changes are respected on the next utterance. Use **Undo Last Edit** / **Clear All** as needed.

## Run on your own GPU server (e.g. over SSH / Tailscale)
```bash
git clone https://github.com/shahidibrahimvn015/multilingual-voice-editor && cd multilingual-voice-editor
pip install -r requirements.txt
python app.py            # serves on 127.0.0.1:7860 only (no public link)
```
From your laptop: `ssh -L 7860:localhost:7860 user@server`, then open `http://localhost:7860`
(localhost keeps browser mic access working). Set `GRADIO_SHARE=1` only if you want a public link.

## Run on Kaggle (free GPU alternative)
Upload `notebooks/run_on_kaggle.ipynb` to Kaggle (File → Import Notebook, or paste the GitHub URL).
Set Accelerator to **GPU T4 ×2**, turn **Internet** on, then run all cells.
