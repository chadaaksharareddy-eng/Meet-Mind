import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "openai/whisper-small")
DB_PATH = os.getenv("MEETMIND_DB", "meetmind.db")
CHUNK_WORDS = 180   # words per retrieval chunk
TOP_K = 4           # chunks sent to the LLM for each questionw