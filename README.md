# MeetMind: AI Lecture and Meeting Intelligence Assistant

Upload a lecture or meeting recording, or paste a transcript, and get:
- Speech-to-text with Whisper (runs locally)
- AI analysis: summary, key points, decisions, action items, open questions, sentiment (Google Gemini)
- Q&A over the transcript, with answers cited to the source excerpts
- Offline fallback when no API key is set
- Saved session history in SQLite

## Setup (Python 3.13)

    py -3.13 -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env      # then add your GEMINI_API_KEY
    streamlit run app.py

FFmpeg must be installed and on PATH to transcribe audio files.

## Files
- `app.py`: Streamlit user interface
- `config.py`: settings loaded from `.env`
- `llm.py`: Gemini client
- `transcribe.py`: Whisper speech-to-text
- `analysis.py`: meeting analysis and offline fallback
- `rag.py`: question answering over the transcript
- `storage.py`: SQLite saved sessions (`meetmind.db`)