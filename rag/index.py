"""Knowledge base loading, chunking and retrieval.

Two retrieval back ends share one interface:
  * Dense: embeddings stored in ChromaDB, cosine/HNSW. Default embeddings are the open-source
    all-MiniLM-L6-v2 model run locally (no key, no cost); EMBEDDINGS=openai uses text-embedding-3-small.
  * BM25 keyword search: RETRIEVER=bm25, and the automatic fallback if the dense index cannot be built.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import config
from .chunking import chunk_text


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    text: str
    meta: dict = field(default_factory=dict)
    score: float = 0.0
    coverage: float = 1.0   # share of query terms found in the best-matching entry (BM25 mode)


def load_sources() -> list[dict]:
    with open(config.SOURCES_FILE, encoding="utf-8") as f:
        return json.load(f)


def build_chunks(sources: list[dict] | None = None) -> list[Chunk]:
    sources = sources if sources is not None else load_sources()
    out = []
    for s in sources:
        for i, piece in enumerate(chunk_text(s["text"], config.CHUNK_TOKENS, config.CHUNK_OVERLAP)):
            meta = {k: s.get(k, "") for k in ("title", "publisher", "provider", "category", "url", "checked", "content_type")}
            meta["source_id"] = s["id"]
            out.append(Chunk(f"{s['id']}#{i}", s["id"], piece, meta))
    return out


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the is are was were be to of in on for and or with my i me do does how what when can will it this that your you from by at as if not no".split())


_SYNONYMS = {"upc": "porting code", "mnp": "number portability", "escalate": "appeal appellate",
             "unresolved": "not resolved satisfied", "esim": "esim", "e": "", "operator": "provider operator",
             "switch": "port", "change": "port", "keep": "port", "deposit": "deposit refund", "close": "closure close"}


def _stem(t: str) -> str:
    for suf in ("ability", "ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def tokenize(text: str, expand: bool = False) -> list[str]:
    toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
    if expand:
        toks += [x for t in toks for x in _SYNONYMS.get(t, "").split()]
    return [_stem(t) for t in toks]


def _provider_ok(meta: dict, provider: str | None) -> bool:
    """Regulator documents (provider 'All') always pass; operator documents only for the selected operator."""
    if not provider or provider == "Not sure":
        return True
    return meta.get("provider") in ("All", provider)


class BM25Retriever:
    backend = "BM25 (offline)"

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        # Score at FAQ-entry level (more units = stabler IDF); a chunk scores as its best entry.
        self.units = [(i, e) for i, c in enumerate(chunks) for e in c.text.split("\n\n") if e.strip()]
        self.bm25 = BM25Okapi([tokenize(e + " " + chunks[i].meta.get("title", "")) for i, e in self.units])

    def search(self, query: str, k: int = config.TOP_K, provider: str | None = None) -> list[Chunk]:
        qt = tokenize(query, expand=True)
        core = set(tokenize(query)) - {"jio", "airtel", "vi", "vodafone", "idea", "bsnl"}  # operator names prove nothing
        scores = self.bm25.get_scores(qt)
        best = [0.0] * len(self.chunks)
        cover = [0.0] * len(self.chunks)
        for (i, e), sc in zip(self.units, scores):
            if sc > best[i]:
                best[i] = float(sc)
                words = set(tokenize(e + " " + self.chunks[i].meta.get("title", ""), expand=True))
                cover[i] = len(core & words) / (len(core) or 1)
        ranked = sorted(range(len(self.chunks)), key=lambda i: -best[i])
        out = []
        for i in ranked:
            c = self.chunks[i]
            if _provider_ok(c.meta, provider):
                out.append(Chunk(c.chunk_id, c.source_id, c.text, c.meta, best[i], cover[i]))
            if len(out) == k:
                break
        return out

    def relevant(self, chunk: Chunk) -> bool:
        return chunk.score >= config.MIN_BM25_SCORE and chunk.coverage >= config.MIN_COVERAGE


class ChromaRetriever:
    backend = "Embeddings + ChromaDB"

    def __init__(self, chunks: list[Chunk], rebuild: bool = False):
        import hashlib
        import sys
        try:  # Streamlit Community Cloud ships an old sqlite3; Chroma needs >= 3.35
            __import__("pysqlite3")
            sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
        except ImportError:
            pass
        import chromadb
        self.chunks = chunks
        if config.EMBEDDINGS == "openai":
            from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
            ef = OpenAIEmbeddingFunction(api_key=config.OPENAI_API_KEY, model_name=config.EMBEDDING_MODEL)
            self.backend = f"OpenAI {config.EMBEDDING_MODEL} + ChromaDB"
        else:  # open-source all-MiniLM-L6-v2 via ONNX, downloaded once (~80 MB) and run locally
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            ef = DefaultEmbeddingFunction()
            self.backend = f"Local {config.EMBEDDING_MODEL} embeddings + ChromaDB"
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        # The collection name carries a hash of the content and embedding model, so any change re-indexes.
        digest = hashlib.sha1((config.EMBEDDING_MODEL + "".join(c.chunk_id + c.text for c in chunks)).encode()).hexdigest()[:10]
        name = f"{config.COLLECTION}_{digest}"
        # Old collections are kept (another process, e.g. the running app, may still use one); rebuild clears this one.
        if rebuild and name in [getattr(c, "name", c) for c in client.list_collections()]:
            client.delete_collection(name)
        self.col = client.get_or_create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
        if self.col.count() == 0:
            self.col.add(ids=[c.chunk_id for c in chunks], documents=[c.text for c in chunks],
                         metadatas=[c.meta for c in chunks])

    def search(self, query: str, k: int = config.TOP_K, provider: str | None = None) -> list[Chunk]:
        where = None
        if provider and provider != "Not sure":
            where = {"provider": {"$in": ["All", provider]}}
        res = self.col.query(query_texts=[query], n_results=k, where=where)
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append(Chunk(cid, meta["source_id"], doc, meta, 1.0 - float(dist)))  # cosine similarity
        return out

    def relevant(self, chunk: Chunk) -> bool:
        return chunk.score >= config.MIN_SIMILARITY


def get_retriever(rebuild: bool = False):
    chunks = build_chunks()
    if config.RETRIEVER == "bm25":
        return BM25Retriever(chunks)
    try:
        return ChromaRetriever(chunks, rebuild=rebuild)
    except Exception as e:  # e.g. the embedding model could not be downloaded
        import logging
        logging.getLogger(__name__).warning("Dense index unavailable (%s); using BM25", e)
        r = BM25Retriever(chunks)
        r.backend = "BM25 (dense index unavailable)"
        return r
