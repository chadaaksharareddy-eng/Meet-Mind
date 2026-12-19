"""Structured meeting analysis with an LLM, plus an offline extractive fallback."""
import re

from sklearn.feature_extraction.text import CountVectorizer

SYSTEM = (
    "You are an expert analyst of meetings and lectures. Be precise. "
    "Never invent names, dates, or decisions that the transcript does not support."
)

ANALYSIS_PROMPT = """Analyze the transcript below and return JSON with these keys:
- "title": short descriptive title (max 8 words)
- "summary": 5-8 sentence summary
- "key_points": list of strings
- "decisions": list of strings (empty if none)
- "action_items": list of objects {{"task": str, "owner": str or "unassigned", "due": str or null}}
- "topics": list of strings
- "questions_raised": list of strings
- "sentiment": one of "positive", "neutral", "negative"
- "speaker_style": one sentence on tone and structure (lecture, brainstorm, standup, etc.)

Transcript:
{transcript}
"""


def keywords(text: str, n: int = 10) -> list[str]:
    try:
        vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
        counts = vec.fit_transform([text]).toarray()[0]
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    order = counts.argsort()[::-1][:n]
    return [terms[i] for i in order if counts[i] > 1]


def extractive_summary(text: str, n: int = 5) -> list[str]:
    """Pick the sentences with the most frequent keywords, kept in their original order."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 4]
    if len(sentences) <= n:
        return sentences
    top_terms = set(keywords(text, 30))
    scored = []
    for i, s in enumerate(sentences):
        words = set(re.findall(r"[a-z0-9]+", s.lower()))
        hits = sum(1 for t in top_terms if t.split()[0] in words)
        scored.append((hits / (len(words) ** 0.5 or 1), i, s))
    best = sorted(scored, reverse=True)[:n]
    return [s for _, _, s in sorted(best, key=lambda x: x[1])]


def analyze(transcript: str, llm=None) -> dict:
    result = {"word_count": len(transcript.split()), "keywords": keywords(transcript)}
    if llm and llm.available:
        try:
            data = llm.complete_json(ANALYSIS_PROMPT.format(transcript=transcript[:100_000]), system=SYSTEM)
            return {**result, "mode": "llm", **data}
        except Exception as exc:  # keep the reason and fall back to offline mode
            result["llm_error"] = str(exc)
    points = extractive_summary(transcript)
    return {
        **result,
        "mode": "extractive",
        "title": "Untitled session",
        "summary": " ".join(points),
        "key_points": points,
        "decisions": [],
        "action_items": [],
        "topics": result["keywords"],
        "questions_raised": [],
        "sentiment": "neutral",
        "speaker_style": "Set GEMINI_API_KEY for full AI analysis.",
    }