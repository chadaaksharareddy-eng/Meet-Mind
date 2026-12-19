import html
import json
import os
import tempfile

import streamlit as st

from analysis import analyze
from config import LLM_MODEL
from llm import LLMClient
from rag import answer
from storage import get_meeting, list_meetings, save_meeting
from transcribe import transcribe_file

st.set_page_config(page_title="MeetMind", page_icon="🧠", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;800&family=Nunito:wght@400;600;800&display=swap');

@keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-8px); } }
@keyframes pop { from { opacity: 0; transform: translateY(10px) scale(.98); } to { opacity: 1; transform: none; } }
@keyframes shimmer { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }

.stApp {
    background:
        radial-gradient(circle 700px at 0% 0%, #ffd9ec55, transparent 60%),
        radial-gradient(circle 700px at 100% 0%, #cfe9ff55, transparent 60%),
        linear-gradient(160deg, #fff8fc 0%, #f4f1ff 55%, #eefcff 100%);
    font-family: 'Nunito', 'Segoe UI', sans-serif;
    color: #4a3b63;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem; max-width: 1180px; }
h1, h2, h3, h4 { font-family: 'Baloo 2', 'Nunito', sans-serif; color: #6d4aa8 !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffe4f1 0%, #e9e1ff 100%);
    border-right: 2px dashed #e4d7ff;
}

/* Hero */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #ffd6e8, #d9ccff, #c5f0ff, #ffd6e8);
    background-size: 300% 300%;
    animation: shimmer 14s linear infinite, pop .6s ease both;
    border-radius: 34px; padding: 2rem 2.4rem;
    display: flex; align-items: center; gap: 1.8rem;
    box-shadow: 0 20px 45px rgba(160,120,220,.25);
    margin-bottom: 1.2rem;
}
.mascot { font-size: 4.4rem; animation: floaty 3.2s ease-in-out infinite; filter: drop-shadow(0 8px 10px rgba(120,80,180,.25)); }
.hero h1 { margin: 0; font-size: 2.6rem; font-weight: 800; color: #5b3d9a !important; }
.hero p { margin: .35rem 0 0; font-size: 1.1rem; color: #6b5a84; }
.chip {
    display: inline-block; background: rgba(255,255,255,.85); color: #7a5cc0;
    padding: .3rem .9rem; border-radius: 999px; font-weight: 800; font-size: .82rem;
    margin: .8rem .35rem 0 0; box-shadow: 0 3px 8px rgba(160,120,220,.15);
}

/* Pipeline strip */
.pipeline { display: flex; gap: .5rem; flex-wrap: wrap; margin: .2rem 0 1.4rem; }
.step {
    flex: 1; min-width: 150px; background: #fff; border-radius: 20px; padding: .8rem 1rem;
    border: 2px solid #efe6ff; box-shadow: 0 6px 16px rgba(160,120,220,.08);
    font-weight: 800; color: #7a5cc0; display: flex; gap: .6rem; align-items: center;
}
.step .n {
    width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;
    background: linear-gradient(135deg, #ff9ccb, #b99cff); color: #fff; font-size: .9rem;
}

/* Stat cards */
.stat {
    background: #fff; border-radius: 24px; padding: 1rem .6rem; text-align: center;
    box-shadow: 0 10px 25px rgba(160,120,220,.15); animation: pop .4s ease both;
}
.stat .emoji { font-size: 1.7rem; }
.stat .value { font-family: 'Baloo 2', sans-serif; font-size: 2rem; font-weight: 800; color: #ff7eb6; line-height: 1.1; }
.stat .label { font-size: .75rem; color: #9b8bb4; font-weight: 800; text-transform: uppercase; letter-spacing: .08em; }

/* Mini cards */
.item {
    background: #fff; border-radius: 18px; padding: .9rem 1rem; margin-bottom: .6rem;
    border-left: 6px solid #b99cff; box-shadow: 0 6px 16px rgba(160,120,220,.08);
    animation: pop .35s ease both;
}
.item .task { font-weight: 800; color: #4a3b63; }
.tag {
    display: inline-block; font-size: .78rem; font-weight: 800; padding: .2rem .6rem;
    border-radius: 999px; margin: .4rem .3rem 0 0;
}
.tag-owner { background: #ffe4f1; color: #c2417a; }
.tag-due { background: #d8f5ff; color: #1b7a9c; }
.tag-none { background: #f1edf9; color: #8a7aa6; }
.num-item { display: flex; gap: .7rem; align-items: flex-start; margin-bottom: .6rem; }
.num-item .dot {
    min-width: 28px; height: 28px; border-radius: 10px; display: grid; place-items: center;
    background: linear-gradient(135deg, #ffd6e8, #d9ccff); color: #7a5cc0; font-weight: 800; font-size: .85rem;
}
.sentiment {
    display: inline-block; padding: .4rem 1rem; border-radius: 999px; font-weight: 800;
    background: #fff; box-shadow: 0 4px 12px rgba(160,120,220,.15); color: #7a5cc0;
}
.topic {
    display: inline-block; background: linear-gradient(135deg, #f0e9ff, #ffe9f4); color: #7a5cc0;
    padding: .35rem .8rem; border-radius: 999px; font-weight: 700; margin: .25rem .25rem 0 0; font-size: .9rem;
}

/* Bubbles */
.bubble-ok, .bubble-warn {
    display: inline-block; padding: .4rem 1rem; border-radius: 999px; font-weight: 800; font-size: .9rem;
}
.bubble-ok { background: #d8fbe8; color: #1f9d5b; }
.bubble-warn { background: #fff1d6; color: #b7791f; }

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 2px dashed #e4d7ff !important;
    border-radius: 28px !important;
    box-shadow: 0 12px 30px rgba(160,120,220,.12);
}

/* Inputs */
textarea, input[type="text"] {
    background: #fdfbff !important; color: #4a3b63 !important;
    border: 2px solid #eadcff !important; border-radius: 18px !important;
    font-family: 'Nunito', sans-serif !important; font-size: 1rem !important;
}
textarea:focus, input[type="text"]:focus { border-color: #c4a7ff !important; box-shadow: 0 0 0 3px #efe6ff !important; }
div[data-testid="stSlider"] [role="slider"] { background: #ff8fc7 !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 999px; font-weight: 800; padding: .55rem 1.25rem;
    border: 2px solid #e4d7ff; background: #ffffff; color: #7a5cc0;
    transition: transform .15s ease, box-shadow .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-3px) rotate(-1deg);
    box-shadow: 0 8px 18px rgba(160,120,220,.25); border-color: #c4a7ff;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #ff9ccb, #b99cff); color: #fff; border: none;
    box-shadow: 0 10px 22px rgba(255,156,203,.45);
}

/* Tabs */
button[data-baseweb="tab"] { font-weight: 800 !important; font-size: 1.05rem; color: #9b8bb4 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: #ff7eb6 !important; }

/* Expanders and chat */
div[data-testid="stExpander"] {
    background: #fff; border: 2px solid #efe6ff; border-radius: 22px; margin-bottom: .8rem;
}
div[data-testid="stExpander"] summary p { font-weight: 800; color: #7a5cc0; }
div[data-testid="stChatMessage"] {
    background: #fff; border-radius: 22px; border: 2px solid #efe6ff; padding: .8rem 1rem;
    box-shadow: 0 6px 16px rgba(160,120,220,.08); margin-bottom: .6rem;
}
div[data-testid="stAlert"] { border-radius: 20px; }
pre, code { border-radius: 16px !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SENTIMENT = {"positive": "😊 Positive", "neutral": "😌 Neutral", "negative": "😟 Needs attention"}


def esc(value) -> str:
    return html.escape(str(value))


def stat(emoji: str, label: str, value) -> None:
    st.markdown(
        f'<div class="stat"><div class="emoji">{emoji}</div>'
        f'<div class="value">{esc(value)}</div><div class="label">{esc(label)}</div></div>',
        unsafe_allow_html=True,
    )


def render_action_items(items: list) -> None:
    if not items:
        st.markdown('<div class="item"><span class="task">No action items found 🌤️</span></div>',
                    unsafe_allow_html=True)
        return
    for item in items:
        if isinstance(item, dict):
            task = item.get("task", "")
            owner = item.get("owner") or "unassigned"
            due = item.get("due")
            due_tag = f'<span class="tag tag-due">📅 {esc(due)}</span>' if due else '<span class="tag tag-none">📅 no date</span>'
            owner_tag = f'<span class="tag tag-owner">👤 {esc(owner)}</span>'
        else:
            task, owner_tag, due_tag = str(item), "", ""
        st.markdown(
            f'<div class="item"><div class="task">✅ {esc(task)}</div>{owner_tag}{due_tag}</div>',
            unsafe_allow_html=True,
        )


def render_numbered(points: list, empty: str) -> None:
    if not points:
        st.write(empty)
        return
    for i, p in enumerate(points, 1):
        st.markdown(
            f'<div class="num-item"><div class="dot">{i}</div><div>{esc(p)}</div></div>',
            unsafe_allow_html=True,
        )


@st.cache_resource
def get_llm():
    return LLMClient()


llm = get_llm()

st.markdown(
    f"""
    <div class="hero">
        <div class="mascot">🧠</div>
        <div>
            <h1>Hi! I'm MeetMind 🌷</h1>
            <p>Drop in a lecture or meeting. I'll write the notes, spot the action items, and answer your questions.</p>
            <span class="chip">✨ {esc(LLM_MODEL)}</span>
            <span class="chip">🔒 Saved locally</span>
            <span class="chip">🎧 Audio or text</span>
        </div>
    </div>
    <div class="pipeline">
        <div class="step"><span class="n">1</span> Upload or paste</div>
        <div class="step"><span class="n">2</span> Transcribe</div>
        <div class="step"><span class="n">3</span> Analyze with AI</div>
        <div class="step"><span class="n">4</span> Ask questions</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🧠 MeetMind")
    st.caption("AI lecture and meeting intelligence 🌸")
    if llm.available:
        st.markdown('<span class="bubble-ok">🌸 AI ready</span>', unsafe_allow_html=True)
        st.caption(f"Model: {LLM_MODEL}")
    else:
        st.markdown('<span class="bubble-warn">🔑 Offline mode</span>', unsafe_allow_html=True)
        st.caption("Add GEMINI_API_KEY to .env for AI analysis.")
    st.divider()
    st.caption("Tip: a .txt transcript works even without audio tools. 💡")

tab_new, tab_history = st.tabs(["✨ New session", "📚 History"])

with tab_new:
    with st.container(border=True):
        st.markdown("#### 🎙️ Give me the content")
        source = st.radio(
            "Input",
            ["📁 Upload audio or transcript", "📝 Paste transcript"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if source.startswith("📁"):
            upload = st.file_uploader(
                "Audio (wav, mp3, m4a, mp4, flac, ogg) or transcript (.txt, .md)",
                type=["wav", "mp3", "m4a", "mp4", "flac", "ogg", "txt", "md"],
            )
            if upload and st.button("🎧 Transcribe", type="primary"):
                with st.spinner("Listening carefully... 🎧"):
                    suffix = os.path.splitext(upload.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(upload.getvalue())
                        path = tmp.name
                    try:
                        st.session_state["transcript"] = transcribe_file(path)
                        st.session_state.pop("analysis", None)
                    finally:
                        os.unlink(path)
                st.toast("Transcript ready! 🎉")
        else:
            pasted = st.text_area(
                "Paste the transcript",
                height=180,
                placeholder="Paste your lecture or meeting notes here... 🌷",
            )
            if st.button("💌 Use this transcript", type="primary") and pasted.strip():
                st.session_state["transcript"] = pasted
                st.session_state.pop("analysis", None)
                st.toast("Got it! 💌")

    transcript = st.session_state.get("transcript", "")

    if transcript:
        with st.expander(f"📜 Your transcript ({len(transcript.split())} words)"):
            st.write(transcript)

        if st.button("✨ Analyze and save"):
            with st.spinner("Thinking hard... 🧠"):
                result = analyze(transcript, llm)
                st.session_state["analysis"] = result
                st.session_state["qa"] = []
                save_meeting(result.get("title", "Untitled session"), transcript, result)
            st.toast("Saved to your history 📚")

    analysis = st.session_state.get("analysis")
    if analysis:
        st.write("")
        head_l, head_r = st.columns([3, 1])
        head_l.markdown(f"## 🌟 {esc(analysis.get('title', 'Session'))}")
        head_r.markdown(
            f'<div style="text-align:right"><span class="sentiment">'
            f'{SENTIMENT.get(analysis.get("sentiment", "neutral"), "😌 Neutral")}</span></div>',
            unsafe_allow_html=True,
        )
        if analysis.get("llm_error"):
            st.error(f"AI analysis failed, showing the offline result: {analysis['llm_error']}")

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            stat("📝", "Words", analysis["word_count"])
        with s2:
            stat("✅", "Action items", len(analysis.get("action_items", [])))
        with s3:
            stat("💡", "Key points", len(analysis.get("key_points", [])))
        with s4:
            stat("❓", "Open questions", len(analysis.get("questions_raised", [])))

        with st.container(border=True):
            st.markdown("#### 🌈 Summary")
            st.write(analysis.get("summary", ""))

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("#### 💡 Key points")
                render_numbered(analysis.get("key_points", []), "None found")
                st.markdown("#### 🏁 Decisions")
                render_numbered(analysis.get("decisions", []), "No decisions recorded")
        with col2:
            with st.container(border=True):
                st.markdown("#### ✅ Action items")
                render_action_items(analysis.get("action_items", []))
                st.markdown("#### ❓ Open questions")
                render_numbered(analysis.get("questions_raised", []), "None")

        with st.container(border=True):
            st.markdown("#### 🏷️ Topics")
            topics = analysis.get("topics", []) or analysis.get("keywords", [])
            if topics:
                st.markdown("".join(f'<span class="topic">{esc(t)}</span>' for t in topics),
                            unsafe_allow_html=True)
            else:
                st.write("No topics found")

        st.download_button(
            "📥 Download analysis (JSON)",
            json.dumps(analysis, indent=2),
            file_name="meetmind_analysis.json",
            mime="application/json",
        )

        st.markdown("#### 💬 Ask your transcript")
        history = st.session_state.setdefault("qa", [])
        for turn in history:
            with st.chat_message("user", avatar="🙋"):
                st.write(turn["q"])
            with st.chat_message("assistant", avatar="🧠"):
                st.write(turn["a"])
                for i, ex in enumerate(turn["excerpts"], 1):
                    with st.expander(f"📎 Source excerpt [{i}]"):
                        st.write(ex)

        question = st.chat_input("Ask anything about this session... 💭")
        if question:
            result = answer(question, transcript, llm)
            history.append({"q": question, "a": result["answer"], "excerpts": result["excerpts"]})
            st.rerun()

with tab_history:
    meetings = list_meetings()
    if not meetings:
        st.info("No saved sessions yet. Create your first one in the New session tab! 🌱")
    else:
        options = {f"#{m[0]} · {m[2]}": m[0] for m in meetings}
        choice = st.selectbox("📚 Choose a saved session", list(options))
        meeting = get_meeting(options[choice])
        if meeting:
            data = meeting["analysis"]
            with st.container(border=True):
                st.markdown(f"### 🌟 {esc(meeting['title'])}")
                st.caption(f"Mode: {data.get('mode', 'unknown')} · "
                           f"{SENTIMENT.get(data.get('sentiment', 'neutral'), '😌 Neutral')}")
                render_numbered(data.get("summary", "").split(". ") if data.get("summary") else [],
                                "No summary saved")
                st.markdown("#### ✅ Action items")
                render_action_items(data.get("action_items", []))
            with st.expander("📜 Full transcript"):
                st.write(meeting["transcript"])