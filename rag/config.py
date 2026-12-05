"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

try:  # optional .env support
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
# Prefer the official pages' own text (written by ingest.py) when it exists; else the bundled notes.
_LIVE = DATA_DIR / "sources_live.json"
SOURCES_FILE = Path(os.getenv("TELEASSIST_SOURCES") or (_LIVE if _LIVE.exists() else DATA_DIR / "sources.json"))
CHROMA_DIR = Path(os.getenv("TELEASSIST_CHROMA_DIR", ROOT / "chroma_db"))
COLLECTION = "teleassist_kb"

# Phase 2 configuration
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K = int(os.getenv("TOP_K", 5))

# ---- Answer model (LLM). Free options first; the first key found wins unless LLM_PROVIDER is set.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")        # free: https://console.groq.com/keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")    # free: https://aistudio.google.com/apikey
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")    # paid
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").lower()  # groq | gemini | openai ; blank = auto

_LLM = {  # provider -> (key attribute, OpenAI-compatible base URL, default model)
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "openai": ("OPENAI_API_KEY", None, "gpt-4o-mini"),
}
LLM_MODEL_OVERRIDE = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL", "")

# ---- Embeddings. "local" = open-source all-MiniLM-L6-v2 run on this machine (ONNX, no key, no cost).
EMBEDDINGS = os.getenv("EMBEDDINGS", "local").lower()          # local | openai
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2" if EMBEDDINGS == "local" else "text-embedding-3-small")
RETRIEVER = os.getenv("RETRIEVER", "dense").lower()            # dense (embeddings + ChromaDB) | bm25


def llm_provider() -> str:
    """The active answer-model provider, or '' when no key is set (extractive mode)."""
    import sys
    me = sys.modules[__name__]
    if LLM_PROVIDER in _LLM and getattr(me, _LLM[LLM_PROVIDER][0]):
        return LLM_PROVIDER
    for name, (key, _, _) in _LLM.items():
        if getattr(me, key):
            return name
    return ""


def llm_settings() -> tuple[str, str | None, str]:
    """(api_key, base_url, model) for the active provider."""
    import sys
    name = llm_provider()
    if not name:
        return "", None, ""
    key, base, default = _LLM[name]
    return getattr(sys.modules[__name__], key), base, LLM_MODEL_OVERRIDE or default


def llm_label() -> str:
    name = llm_provider()
    return f"{name.capitalize()} `{llm_settings()[2]}`" if name else ""


# Relevance thresholds (calibrate with eval/run_eval.py; these are starting points)
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", 0.30))   # cosine similarity, dense retrieval
MIN_BM25_SCORE = float(os.getenv("MIN_BM25_SCORE", 3.0))    # raw BM25 score, offline mode
MIN_COVERAGE = float(os.getenv("MIN_COVERAGE", 0.5))        # share of query terms matched, offline mode

PROVIDERS = ["Not sure", "Jio", "Airtel", "Vi", "BSNL"]
MAX_QUESTION_CHARS = 500

REFUSAL = "I cannot answer this question reliably using the available telecom knowledge base."


def use_llm() -> bool:
    return bool(llm_provider())


use_openai = use_llm  # backwards-compatible name
