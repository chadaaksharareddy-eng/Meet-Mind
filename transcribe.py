"""Speech-to-text with Whisper (Hugging Face transformers). .txt and .md files are read directly."""
from config import WHISPER_MODEL

_asr = None


def _get_asr():
    global _asr
    if _asr is None:  # load the model once and reuse it
        from transformers import pipeline
        _asr = pipeline("automatic-speech-recognition", model=WHISPER_MODEL, chunk_length_s=30)
    return _asr


def normalize(text: str) -> str:
    return " ".join(text.split())


def transcribe_file(path: str) -> str:
    if path.lower().endswith((".txt", ".md")):
        with open(path, encoding="utf-8") as f:
            return normalize(f.read())
    # Audio and video are decoded with FFmpeg, which must be on PATH.
    result = _get_asr()(path)
    return normalize(result["text"])