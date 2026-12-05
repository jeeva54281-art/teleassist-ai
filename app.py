"""TeleAssist AI - Streamlit interface (Phase 4 design).

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import streamlit as st

# Streamlit Cloud secrets -> environment, before the config module reads them
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(_k, str(_v))
except Exception:   # no secrets file locally
    pass

from rag import config  # noqa: E402
from rag.pipeline import DECLINE_REASONS, Result, TeleAssist  # noqa: E402

st.set_page_config(page_title="TeleAssist AI", page_icon="📶", layout="centered")

TEAL, DEEP, TINT, TINTB, INK, MUTED, LINE = "#0f766e", "#0b5f58", "#e3f2ef", "#9fd3cb", "#0f1419", "#59636e", "#e3e3dc"
AMBER, AMBERB, AMBERINK = "#fbf1e3", "#ecd3ae", "#8a5a1f"

st.markdown(f"""
<style>
.stApp {{ background:#fafaf7; }}
.block-container {{ padding-top:3.6rem; max-width:820px; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {{ background:{TINT}; }}
.ta-head {{ background:{DEEP}; color:#fff; border-radius:14px; padding:16px 22px; display:flex; justify-content:space-between; align-items:center; }}
.ta-head b {{ font-size:1.15rem; letter-spacing:.04em; }}
.ta-head small {{ display:block; color:{TINTB}; font-size:.82rem; margin-top:2px; }}
.ta-head span {{ font-size:.72rem; font-weight:600; letter-spacing:.1em; color:#bfe6df; }}
.ta-welcome {{ text-align:center; margin:22px 0 6px; }}
.ta-welcome h2 {{ font-size:1.6rem; margin:0; color:{INK}; }}
.ta-welcome p {{ color:{MUTED}; font-size:.92rem; margin:4px 0 0; }}
.ta-status {{ display:inline-block; font-size:.7rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; padding:3px 9px; border-radius:999px; margin-bottom:6px; }}
.ta-ok {{ background:{TEAL}; color:#fff; }}
.ta-cl {{ background:#f1f1ec; color:{MUTED}; border:1px solid {LINE}; }}
.ta-no {{ background:{AMBER}; color:{AMBERINK}; border:1px solid {AMBERB}; }}
.ta-reason {{ background:{AMBER}; border-left:3px solid {AMBERINK}; padding:8px 12px; color:#5e4426; font-size:.88rem; border-radius:4px; margin-top:6px; }}
.ta-src {{ border-top:1px solid {LINE}; padding:8px 0; font-size:.86rem; }}
.ta-src b {{ color:{INK}; }}
.ta-src .meta {{ color:{MUTED}; font-size:.78rem; }}
.ta-src .ex {{ color:#2a3138; background:#f1f1ec; padding:6px 10px; border-radius:6px; margin-top:4px; font-size:.82rem; }}
.ta-disc {{ text-align:center; color:#8a929b; font-size:.75rem; margin-top:4px; }}
div[data-testid="stButton"] button {{ border-radius:10px; border:1px solid {LINE}; background:#fff; text-align:left; }}
div[data-testid="stButton"] button:hover {{ border-color:{TEAL}; color:{DEEP}; }}
</style>
""", unsafe_allow_html=True)

TOPICS = [
    ("01", "Network issues", "My Jio mobile internet is not working."),
    ("02", "Billing & recharge", "How do I escalate an unresolved billing complaint?"),
    ("03", "SIM & portability", "How do I port my mobile number to another operator?"),
    ("04", "Consumer rights", "How long does a provider have to close my connection and refund my deposit?"),
]
STATUS_LABEL = {"answer": ("Grounded answer", "ta-ok"), "clarify": ("Needs clarification", "ta-cl"),
                "decline": ("Cannot answer reliably", "ta-no")}


# ------------------------------------------------------------------ state
@st.cache_resource(show_spinner="Loading the telecom knowledge base…")
def load_bot() -> tuple[TeleAssist, dict]:
    """Build the assistant once per server. With REFRESH_SOURCES=true, first pull the official
    pages' own text (ingest.py); any page that cannot be fetched keeps its condensed notes."""
    kb = {"verbatim": 0, "notes": 0}
    if os.getenv("REFRESH_SOURCES", "").lower() == "true":
        import ingest
        live = Path(os.getenv("TMPDIR", "/tmp")) / "teleassist_sources_live.json"
        sources, _ = ingest.refresh(live, verbose=False)
        config.SOURCES_FILE = live
    else:
        import json
        sources = json.load(open(config.SOURCES_FILE, encoding="utf-8"))
    for s in sources:
        kb["verbatim" if s.get("content_type") == "verbatim" else "notes"] += 1
    return TeleAssist(), kb


ss = st.session_state
ss.setdefault("chats", {})            # chat_id -> list of messages
ss.setdefault("titles", {})
ss.setdefault("current", None)
ss.setdefault("pending", None)        # question waiting to be answered (from a tile or retry)
ss.setdefault("busy", False)


def new_chat():
    cid = str(uuid.uuid4())[:8]
    ss.chats[cid] = []
    ss.titles[cid] = "New chat"
    ss.current = cid


if ss.current is None:
    new_chat()
messages = ss.chats[ss.current]

# ------------------------------------------------------------------ knowledge base (empty/error state)
kb_error, kb = None, {}
try:
    bot, kb = load_bot()
except Exception as e:  # missing index, bad key, broken sources file
    bot, kb_error = None, e

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### TeleAssist AI")
    provider = st.selectbox("Your telecom provider", config.PROVIDERS, index=0,
                            help="Used to filter operator-specific documents. Regulator (TRAI) guidance applies to everyone.")
    if st.button("＋ New chat", use_container_width=True):
        new_chat()
        st.rerun()
    if len(ss.chats) > 1:
        st.caption("Chat history")
        for cid in reversed(list(ss.chats)):
            label = ("● " if cid == ss.current else "") + ss.titles[cid][:34]
            if st.button(label, key=f"h_{cid}", use_container_width=True):
                ss.current = cid
                st.rerun()
    st.divider()
    if bot:
        n_src = len({c.source_id for c in bot.retriever.chunks}) if hasattr(bot.retriever, "chunks") else "—"
        st.caption(f"**Knowledge base:** ready · {n_src} official sources "
                   f"({kb.get('verbatim', 0)} full page text, {kb.get('notes', 0)} condensed notes)")
        st.caption(f"**Retrieval:** {bot.retriever.backend}")
        st.caption("**Answers:** " + (config.llm_label() if config.use_llm()
                                       else "extractive mode (no API key): quotes the best-matching official passage"))
    else:
        st.caption("**Knowledge base:** unavailable")
    if not config.use_llm() and os.getenv("ALLOW_KEY_FORM", "true").lower() == "true":
        with st.expander("Turn on AI answers (free key)", expanded=True):
            st.caption("Paste a Groq key (free at [console.groq.com/keys](https://console.groq.com/keys)) or an "
                       "OpenAI key, then click Save. It is stored only in the .env file on this computer.")
            new_key = st.text_input("API key", type="password", placeholder="gsk_... or sk-...")
            if st.button("Save key", use_container_width=True):
                k = new_key.strip()
                var = "GROQ_API_KEY" if k.startswith("gsk_") else "OPENAI_API_KEY" if k.startswith("sk-") else ""
                if not var:
                    st.error("That does not look like a Groq key (gsk_...) or an OpenAI key (sk-...).")
                else:
                    import re as _re
                    env = Path(__file__).resolve().parent / ".env"
                    text = env.read_text() if env.exists() else ""
                    if _re.search(rf"(?m)^#? ?{var}=", text):
                        text = _re.sub(rf"(?m)^#? ?{var}=.*$", lambda m: f"{var}={k}", text)
                    else:
                        text += f"\n{var}={k}\n"
                    env.write_text(text)
                    os.environ[var] = k
                    setattr(config, var, k)
                    st.cache_resource.clear()
                    st.rerun()
    st.caption("Information only. For your account, bills or refunds, contact your operator.")

# ------------------------------------------------------------------ header + welcome
st.markdown("""<div class="ta-head"><div><b>TELEASSIST AI</b><small>Telecom Support &amp; Consumer Rights</small></div>
<span>OFFICIAL SOURCES ONLY</span></div>""", unsafe_allow_html=True)

if kb_error:
    st.error("The app is not configured correctly, so answers are paused. "
             "Please check the knowledge base and API key settings (see README).")
    with st.expander("Technical detail for the maintainer"):
        st.code(f"{type(kb_error).__name__}: {kb_error}")

if not messages:
    st.markdown("""<div class="ta-welcome"><h2>How can I help you today?</h2>
<p>Reliable telecom assistance, backed by verified sources.</p></div>""", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (num, label, q) in enumerate(TOPICS):
        with cols[i % 2]:
            if st.button(f"{num}   {label}", key=f"t{i}", use_container_width=True, disabled=bot is None):
                ss.pending = q
                st.rerun()
    st.caption("Ask about SIMs, porting, eSIM, internet settings, billing complaints or consumer rights.")


# ------------------------------------------------------------------ rendering
def render_assistant(m: dict):
    if m["status"] == "error":
        st.error(m["text"])
        if m.get("retry"):
            if st.button("Retry", key=f"retry_{m['id']}"):
                ss.pending = m["retry"]
                st.rerun()
        return
    if m["status"] == "greeting":
        st.markdown(m["text"])
        return
    label, css = STATUS_LABEL[m["status"]]
    st.markdown(f'<span class="ta-status {css}">{label}</span>', unsafe_allow_html=True)
    st.markdown(m["text"])
    if m["status"] == "decline" and m.get("reason") in DECLINE_REASONS:
        st.markdown(f'<div class="ta-reason">{DECLINE_REASONS[m["reason"]]}</div>', unsafe_allow_html=True)
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])})", expanded=True):
            for i, s in enumerate(m["sources"], 1):
                st.markdown(
                    f'<div class="ta-src"><b>[{i}] <a href="{s["url"]}" target="_blank">{s["title"]}</a></b><br>'
                    f'<span class="meta">{s["publisher"]} · provider: {s["provider"]} · last checked {s["checked"]}</span>'
                    f'<div class="ex">“{s["excerpt"]}”</div></div>', unsafe_allow_html=True)
    meta = f'{m.get("seconds", 0)} s'
    if m.get("mode") == "extractive" and m["status"] == "answer":
        meta += " · extractive mode: quoted from the source, not rewritten"
    st.caption(meta)


for m in messages:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "📶"):
        if m["role"] == "user":
            st.markdown(m["text"])
        else:
            render_assistant(m)


def answer(question: str):
    messages.append({"role": "user", "text": question})
    if ss.titles[ss.current] == "New chat":
        ss.titles[ss.current] = question
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="📶"):
        with st.status("Searching the telecom knowledge base…", expanded=False) as status:
            try:
                r: Result = bot.ask(question, provider, on_stage=lambda s: status.update(label=s + "…"))
                status.update(label="Done", state="complete")
                msg = {"role": "assistant", "id": len(messages), "status": r.status, "text": r.text,
                       "reason": r.reason, "seconds": r.seconds, "mode": r.mode,
                       "sources": [s.__dict__ for s in r.sources]}
            except Exception as e:
                status.update(label="Something went wrong", state="error")
                name = type(e).__name__
                if "Authentication" in name or "PermissionDenied" in name or "api_key" in str(e).lower():
                    text = "The app could not sign in to the answer service. Please check the API key in the .env file."
                elif "NotFound" in name and type(e).__module__.startswith("openai"):
                    text = "The answer model is not available. Please check the model name (LLM_MODEL) in the .env file."
                elif "RateLimit" in name or "Timeout" in name or "Connection" in name:
                    text = "TeleAssist could not reach the answer service. Your question was kept; please try again."
                else:
                    text = "Something went wrong while processing your request. Please try again."
                msg = {"role": "assistant", "id": len(messages), "status": "error", "text": text, "retry": question}
        messages.append(msg)
    st.rerun()


if ss.pending and bot:
    q, ss.pending = ss.pending, None
    answer(q)

q = st.chat_input("Ask anything about telecom services...", max_chars=config.MAX_QUESTION_CHARS,
                  disabled=bot is None)
if q and q.strip():
    answer(q.strip())

st.markdown('<div class="ta-disc">AI-generated answers may contain errors. Verify important information with official sources.</div>',
            unsafe_allow_html=True)
