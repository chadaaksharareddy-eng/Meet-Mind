"""Q&A over a transcript: TF-IDF retrieves the relevant chunks, then the LLM answers from them."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CHUNK_WORDS, TOP_K

RAG_SYSTEM = (
    "Answer only from the numbered excerpts. Cite them like [1]. "
    "If the answer is not in the excerpts, say you cannot find it in the transcript."
)


def chunk(text: str, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def retrieve(question: str, transcript: str, k: int = TOP_K) -> list[str]:
    chunks = chunk(transcript)
    if not chunks:
        return []
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(chunks + [question])
    except ValueError:  # the question contains only stop words
        return chunks[:k]
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = [i for i in sims.argsort()[::-1][:k] if sims[i] > 0]
    return [chunks[i] for i in order] or chunks[:1]


def answer(question: str, transcript: str, llm=None) -> dict:
    excerpts = retrieve(question, transcript)
    if not excerpts:
        return {"answer": "The transcript is empty.", "excerpts": []}
    if llm and llm.available:
        context = "\n\n".join(f"[{i + 1}] {e}" for i, e in enumerate(excerpts))
        try:
            text = llm.complete(f"Excerpts:\n{context}\n\nQuestion: {question}", system=RAG_SYSTEM)
            return {"answer": text, "excerpts": excerpts}
        except Exception as exc:
            return {"answer": f"LLM error: {exc}. Most relevant excerpts are shown below.",
                    "excerpts": excerpts}
    return {"answer": "Set GEMINI_API_KEY for generated answers. Most relevant excerpts:",
            "excerpts": excerpts}