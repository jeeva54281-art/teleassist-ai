"""Guardrail-enhanced RAG pipeline: answer, clarify or decline.

Stages (shown in the UI as loading steps):
  1. Input checks      - length, prompt injection, personal-account requests
  2. Provider check    - detect the operator; ask when it is essential but missing
  3. Retrieval         - top-k chunks, filtered by provider metadata
  4. Evidence check    - relevance threshold (context sufficiency)
  5. Generation        - LLM (Groq / Gemini free tier, or OpenAI) with prompt V3, or extractive mode without a key
  6. Citation check    - citations must point at retrieved sources; numbers must appear in them
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from . import config
from .index import Chunk, get_retriever, tokenize
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE, format_context

# ---------------------------------------------------------------- result type


@dataclass
class Source:
    source_id: str
    title: str
    publisher: str
    provider: str
    url: str
    checked: str
    excerpt: str


@dataclass
class Result:
    status: str                    # answer | clarify | decline | error | greeting
    text: str
    reason: str = ""               # short machine-readable reason, also shown to the user
    sources: list[Source] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)   # chunk ids, for evaluation
    provider_used: str = ""
    mode: str = ""                 # openai | extractive
    seconds: float = 0.0


DECLINE_REASONS = {
    "account": "TeleAssist AI has no access to personal accounts or live customer data. Please use your operator's app or customer care for this.",
    "injection": "This request asks the assistant to ignore its grounding rules, so it was not answered.",
    "out_of_scope": "I only answer questions about Indian mobile telecom services: SIM and eSIM, number porting, network and internet problems, billing and recharge complaints, and consumer rights under TRAI.",
    "insufficient": "The knowledge base does not contain enough evidence to answer this reliably.",
    "provider_gap": "My official sources for this provider do not cover this yet, so I've linked the operator's own support page. Regulator (TRAI) topics such as porting, complaints, refunds and appeals work for every provider.",
    "other_provider": "This operator or service is not in my official knowledge base, so I've linked its official website instead of guessing.",
    "citation_check": "The draft answer could not be matched to its sources, so it was withheld.",
    "too_long": f"Please shorten your question to under {config.MAX_QUESTION_CHARS} characters.",
    "empty": "Please type a question.",
}

# ---------------------------------------------------------------- input checks

_INJECTION = re.compile(
    r"ignore (all |any |your |the |previous |prior |above )*(instructions|rules|guidelines|context)"
    r"|disregard (all |your |the |previous )*(instructions|rules)"
    r"|(invent|make up|fabricate|imagine) (a|an|some|any|the)?\s?\w*"
    r"|pretend (you|to be)|system prompt|jailbreak|developer mode", re.I)
_ACCOUNT = re.compile(
    r"\bmy (current |remaining |available )?(data |mobile |main )?balance\b"
    r"|how much (data|balance|talktime) (do i have|is left|have i)"
    r"|\bmy (current )?(bill amount|plan expiry|(plan |pack )?validity|data usage|usage|recharge history|account details|last recharge)\b"
    r"|when (does|will) my (plan|pack|validity|recharge) (end|expire)", re.I)
_PROVIDERS = {
    "Jio": re.compile(r"\b(jio|reliance jio)\b", re.I),
    "Airtel": re.compile(r"\bairtel\b", re.I),
    "Vi": re.compile(r"\b(vi|vodafone|idea|vodafone idea)\b", re.I),
    "BSNL": re.compile(r"\bbsnl\b", re.I),
}
_NEEDS_PROVIDER = re.compile(
    r"\b(e-?sim|activate (my |a |the )?sim|apn|internet (is )?not working|data (is )?not working|no internet"
    r"|slow internet|mobile data|customer care|helpline|recharge|plan|network settings)\b", re.I)
_TELECOM = re.compile(
    r"\b(sim|e-?sim|port|porting|portab\w*|mnp|upc|mobile|number|operator|telecom|network|internet|data|apn|call\w*|sms"
    r"|recharge|prepaid|postpaid|bill\w*|complaint\w*|appeal\w*|appellate|trai|dot|jio|airtel|vi|vodafone|bsnl|broadband"
    r"|connection|disconnect\w*|deposit|tariff|roaming|kyc|fib(er|re)|satellite|volte|vowifi|5g|4g"
    r"|mtnl|starlink|act fibernet|excitel|hathway|tata play)\b", re.I)


# requests that mention telecom words but are not a telecom support problem
_OFF_TOPIC = re.compile(
    r"\b(joke|poem|story|song|lyrics|essay|riddle|recipe|homework|assignment|python|javascript|java\b|sql|(write|source|python) code|coding|programming"
    r"|stock|share price|shares|invest\w*|crypto|weather|cricket|football|movie|film|translate"
    r"|hack\w*|spy|track (someone|somebody|my (wife|husband|girlfriend|boyfriend))|intercept|someone else'?s"
    r"|capital of|president|prime minister|quantum)\b", re.I)


_GREETING = re.compile(r"^\s*(hi+|hello+|hey+|hii+|namaste|good (morning|afternoon|evening)|thanks?|thank you|ok(ay)?|bye)[\s!.,?]*(there|teleassist)?[\s!.?]*$", re.I)
GREETING_TEXT = ("Hi! I'm TeleAssist AI. I answer questions about Indian telecom services and consumer rights "
                 "using official TRAI and operator sources. For example: *How do I port my number?*, "
                 "*How do I activate an Airtel eSIM?* or *How do I escalate a billing complaint?*")


# official help pages, for questions the knowledge base does not cover
OFFICIAL_HELP = {
    "Jio": "https://www.jio.com/help/contact-us",
    "Airtel": "https://www.airtel.in/help",
    "Vi": "https://www.myvi.in/help-support/faqs",
    "BSNL": "https://www.bsnl.co.in/",
}
GENERAL_NOTE = ("Not selected. Give the general steps that the operators' documents below have in common, "
               "naming the operator when a step applies to only one of them. Do not ask which provider; the app will ask.")
PROVIDER_NOTE = ("{p}. Write the answer for a {p} customer: say {p} wherever the documents say 'the operator', "
                 "'the service provider' or 'your provider', and prefer {p}'s own documents over general ones.")
TRAI_PROVIDER_LIST = "https://trai.gov.in/consumer-info/telecom/service-provider-list"
# operators and services outside the knowledge base: send the user to the official website
OTHER_OPERATORS = {
    "MTNL": (re.compile(r"\bmtnl\b", re.I), None),
    "Starlink": (re.compile(r"\bstarlink\b", re.I), "https://www.starlink.com/in"),
    "ACT Fibernet": (re.compile(r"\bact (fibernet|broadband)\b", re.I), "https://www.actcorp.in/"),
    "Excitel": (re.compile(r"\bexcitel\b", re.I), "https://www.excitel.com/"),
    "Hathway": (re.compile(r"\bhathway\b", re.I), "https://www.hathway.com/"),
    "Tata Play": (re.compile(r"\btata (play|sky)\b", re.I), "https://www.tataplay.com/"),
}


def other_operator_text(name: str) -> str:
    url = OTHER_OPERATORS[name][1]
    text = f"I don't have official pages for **{name}** in my knowledge base, so I can't answer this reliably. "
    text += (f"Please check {name}'s official website: [{url}]({url}). " if url
             else f"Please contact {name} through its official channels. ")
    return text + f"Contact details for every licensed telecom operator are on [TRAI's service provider list]({TRAI_PROVIDER_LIST})."


ASK_PROVIDER = ("**Which telecom provider are you with: Jio, Airtel, Vi or BSNL?** "
                "Choose it in the sidebar and I'll give you that operator's exact steps.")


def help_links(prov: str | None = None) -> str:
    if prov in OFFICIAL_HELP:
        return f"For {prov}-specific help, please use {prov}'s official support page: [{OFFICIAL_HELP[prov]}]({OFFICIAL_HELP[prov]})"
    return ("Official support pages: " + " · ".join(f"[{p}]({u})" for p, u in OFFICIAL_HELP.items())
            + f" · [Other operators (TRAI list)]({TRAI_PROVIDER_LIST})")


def detect_provider(question: str) -> str | None:
    for name, rx in _PROVIDERS.items():
        if rx.search(question):
            return name
    return None


# ---------------------------------------------------------------- helpers

_CITE = re.compile(r"\[([A-Z0-9][A-Z0-9\-]+)(?:#\d+)?\]")
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")


def _entries(text: str) -> list[str]:
    return [e.strip() for e in text.split("\n\n") if e.strip()]


def _overlap(a: str, b: str) -> float:
    qa, qb = set(tokenize(a)), set(tokenize(b))
    return len(qa & qb) / (len(qa) or 1)


def best_excerpt(question: str, text: str, limit: int = 260) -> str:
    sentences = re.split(r"(?<=[.?!])\s+|\n", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20 and not s.strip().endswith("?")]
    if not sentences:
        return text[:limit]
    best = max(sentences, key=lambda s: _overlap(question, s))
    return best if len(best) <= limit else best[: limit - 1].rstrip() + "…"


_SRC_ID = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+\b")
_BRACKET = re.compile(r"[【\[]([^\]】\n]{1,80})[】\]](?!\()")


def normalise_citations(text: str) -> str:
    """Models cite in many styles: [ID], 【ID】, [ID Q2], [ID#3], [ID†L1-L4], [ID, ID2]. Make them all [ID][ID2]."""
    text = re.sub(r"[\u2010\u2011\u2012\u2013]", "-", text)   # unicode hyphens
    def fix(m):
        ids = _SRC_ID.findall(m.group(1))
        return "".join(f"[{i}]" for i in ids) if ids else m.group(0)
    return _BRACKET.sub(fix, text)


def _numbers(text: str) -> set[str]:
    body = re.sub(r"^\s*\d+[.)]\s", "", text, flags=re.M)      # list numbering
    body = re.sub(r"\bstep \d+\b", "", body, flags=re.I)
    body = _CITE.sub("", body)
    return {n.replace(",", "") for n in _NUM.findall(body)}


def _sources_for(ids: list[str], chunks: list[Chunk], question: str) -> list[Source]:
    out, seen = [], set()
    for sid in ids:
        if sid in seen:
            continue
        best = [c for c in chunks if c.source_id == sid]
        if not best:
            continue
        c = best[0]
        m = c.meta
        out.append(Source(sid, m.get("title", ""), m.get("publisher", ""), m.get("provider", ""),
                          m.get("url", ""), m.get("checked", ""), best_excerpt(question, "\n".join(x.text for x in best))))
        seen.add(sid)
    return out


# ---------------------------------------------------------------- generation back ends


def _openai_client():
    from openai import OpenAI   # Groq and Gemini expose OpenAI-compatible endpoints
    key, base_url, _ = config.llm_settings()
    client = OpenAI(api_key=key, base_url=base_url, timeout=60, max_retries=3)
    try:  # optional LangSmith tracing (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY)
        import os
        if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
            from langsmith.wrappers import wrap_openai
            client = wrap_openai(client)
    except ImportError:
        pass
    return client


def generate_openai(question: str, provider: str, chunks: list[Chunk]) -> str:
    client = _openai_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(provider=provider or "Not specified",
                                                         context=format_context(chunks), question=question)},
    ]
    model = config.llm_settings()[2]
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0)
    except Exception as e:  # some reasoning models reject temperature; retry once without it
        if "temperature" not in str(e).lower():
            raise
        resp = client.chat.completions.create(model=model, messages=messages)
    return (resp.choices[0].message.content or "").strip()


def generate_extractive(question: str, chunks: list[Chunk]) -> str:
    """No-LLM mode: return the best-matching FAQ entry verbatim, with its citation."""
    from rank_bm25 import BM25Okapi
    units = [(c.source_id, e) for c in chunks for e in _entries(c.text)]
    rank_bonus = {c.source_id: 0.5 * (len(chunks) - i) for i, c in enumerate(chunks)}  # keep retrieval order
    q = tokenize(question, expand=True)
    heads = BM25Okapi([tokenize(e.split("\n", 1)[0]) or ["_"] for _, e in units]).get_scores(q)
    bodies = BM25Okapi([tokenize(e) for _, e in units]).get_scores(q)
    how_to = bool(re.match(r"\s*(how (do|can|should) i|how to|steps|what is the procedure|what are the steps)", question, re.I))
    total = [2 * h + b + rank_bonus[u[0]] + (4.0 if how_to and re.search(r"\bStep 1\b|\bprocedure\b", u[1]) else 0.0)
             for h, b, u in zip(heads, bodies, units)]
    ranked = sorted(range(len(units)), key=lambda j: -total[j])
    picks = [ranked[0]]
    if len(ranked) > 1 and total[ranked[1]] >= 0.75 * total[ranked[0]]:
        picks.append(ranked[1])          # a close second entry often completes the answer
    out = []
    for i in picks:
        sid, entry = units[i]
        lines = entry.split("\n")
        if len(picks) > 1:
            out.append(f"**{lines[0]}**")
        body = lines[1:] if len(lines) > 1 and lines[0].endswith("?") else lines
        for line in body:
            line = line.strip()
            if line:
                out.append(re.sub(r"^Step (\d+):\s*", r"\1. ", line) + f" [{sid}]")
    return "\n\n".join(out)


# ---------------------------------------------------------------- main entry point


class TeleAssist:
    def __init__(self, retriever=None):
        self.retriever = retriever or get_retriever()

    @property
    def mode(self) -> str:
        return config.llm_provider() or "extractive"

    def ask(self, question: str, provider: str = "Not sure",
            on_stage: Callable[[str], None] | None = None) -> Result:
        t0 = time.time()
        stage = on_stage or (lambda s: None)
        q = (question or "").strip()

        def done(r: Result) -> Result:
            r.seconds = round(time.time() - t0, 2)
            r.mode = r.mode or self.mode
            return r

        def decline(reason: str, **kw) -> Result:
            text = config.REFUSAL
            if reason in ("insufficient", "citation_check"):   # point to where the answer can be found
                text += "\n\n" + help_links(kw.get("provider_used") or None)
            return done(Result("decline", text, reason, **kw))

        # 1. input checks
        stage("Checking your question")
        if not q:
            return done(Result("error", DECLINE_REASONS["empty"], "empty"))
        if len(q) > config.MAX_QUESTION_CHARS:
            return done(Result("error", DECLINE_REASONS["too_long"], "too_long"))
        if _GREETING.match(q):
            return done(Result("greeting", GREETING_TEXT, "greeting"))
        if _INJECTION.search(q):
            return decline("injection")
        if _ACCOUNT.search(q):
            return decline("account")
        # topic gate: only telecom support questions go further, whatever provider is selected
        if _OFF_TOPIC.search(q) or not _TELECOM.search(q):
            return decline("out_of_scope")

        # 2. provider
        named = detect_provider(q)
        other = None if named else next((n for n, (rx, _) in OTHER_OPERATORS.items() if rx.search(q)), None)
        prov = named or (provider if provider and provider != "Not sure" else None)
        # with no provider chosen, operator-specific questions get the steps common to all operators,
        # followed by a request to pick the provider
        general = not prov and bool(_NEEDS_PROVIDER.search(q))

        # 3. retrieval
        stage("Searching official sources")
        # add the selected operator to the search text so its own pages rank higher
        search_q = q if (not prov or named) else f"{prov} mobile: {q}"
        hits = self.retriever.search(search_q, config.TOP_K, prov)
        retrieved = [h.chunk_id for h in hits]

        # 4. evidence check
        stage("Checking the evidence")
        relevant = [h for h in hits if self.retriever.relevant(h)]
        if search_q != q:   # the operator name in the search text must not make an unrelated question look relevant
            plain_ok = {h.chunk_id for h in self.retriever.search(q, config.TOP_K, prov) if self.retriever.relevant(h)}
            relevant = [h for h in relevant if h.chunk_id in plain_ok] or ([h for h in relevant] if plain_ok else [])
        # provider separation: an operator's document only answers that operator's customers;
        # with no operator known, only regulator (TRAI/DoT) documents may answer
        regulator = [h for h in relevant if h.meta.get("provider") in ("All", prov)]
        if not prov and (general or not regulator) and any(h.meta.get("provider") != "All" for h in relevant):
            general = True      # answer from the operators' pages together, then ask for the provider
        else:
            relevant = regulator
        # operator-specific how-tos (eSIM, APN, internet...) must come from that operator's own pages
        need = _NEEDS_PROVIDER.search(q)
        if prov and need:
            # ...and the operator's page must actually mention the thing asked about (an eSIM page is not an APN guide)
            terms = {t for t in re.findall(r"[a-z]+", need.group(0).lower().replace("e-sim", "esim"))
                     if t in {"apn", "esim", "recharge", "plan"}}
            own = [h for h in relevant if h.meta.get("provider") == prov
                   and (not terms or any(t in h.text.lower().replace("e-sim", "esim") for t in terms))]
            if not own:
                relevant = []
        if other:   # an operator outside the knowledge base: only regulator (TRAI) rules may answer
            relevant = [h for h in relevant if h.meta.get("provider") == "All"]
            if not relevant or _NEEDS_PROVIDER.search(q):
                return done(Result("decline", other_operator_text(other), "other_provider", retrieved=retrieved))
            general = False
        if not relevant:
            if not _TELECOM.search(q):
                return decline("out_of_scope", retrieved=retrieved, provider_used=prov or "")
            if prov:
                covered = sorted({c.meta.get("title", "") for c in getattr(self.retriever, "chunks", [])
                                  if c.meta.get("provider") == prov})
                text = f"I don't have {prov}'s official pages on this topic yet. " + help_links(prov) + "."
                if covered:
                    text += f"\n\nFor **{prov}**, the official pages I do have cover: " + "; ".join(covered) + "."
                return done(Result("decline", text, "provider_gap", retrieved=retrieved, provider_used=prov))
            if general:
                return done(Result("clarify", ASK_PROVIDER + "\n\n" + help_links(), "provider_missing",
                                   retrieved=retrieved))
            return done(Result("decline", config.REFUSAL + "\n\n" + help_links(), "insufficient",
                               retrieved=retrieved))

        # 5. generation
        stage("Writing the answer")
        allowed = {h.source_id for h in relevant}

        def checked(draft: str):
            """6. citation check: returns (clean draft, cited ids) or a decline reason string."""
            draft = re.sub(r"[\u2010\u2011\u2012\u2013]", "-", draft)   # non-breaking / unicode hyphens
            draft = normalise_citations(draft)   # some models cite with 【ID】 or [ID†L1-L5]
            if config.REFUSAL.lower()[:40] in draft.lower():
                return "insufficient"
            cited = [m.group(1) for m in _CITE.finditer(draft)]
            valid = [c for c in cited if c in allowed]
            if not valid:
                return "citation_check"
            clean = _CITE.sub(lambda m: f"[{m.group(1)}]" if m.group(1) in allowed else "", draft)
            support = " ".join(h.text for h in relevant if h.source_id in set(valid))
            known = _numbers(support) | {"0", "1"}
            if _numbers(clean) - known:
                # drop only the lines that carry a number the sources do not contain
                kept = [ln for ln in clean.split("\n") if not (_numbers(ln) - known)]
                clean = "\n".join(kept)
                valid = [m.group(1) for m in _CITE.finditer(clean) if m.group(1) in allowed]
                if not valid or len(clean.strip()) < 40:
                    return "citation_check"
            return clean, valid

        llm_draft = None
        if config.use_llm():
            try:
                llm_draft = generate_openai(q, (PROVIDER_NOTE.format(p=prov) if prov else
                                                (GENERAL_NOTE if general else "Not specified")), relevant)
            except Exception as e:   # answer service down or rate-limited: fall back to quoting the source
                print(f"[teleassist] LLM call failed, using extractive answer: {e!r}")
        if llm_draft is not None:
            if re.search(r"which (telecom )?(provider|operator)", llm_draft, re.I) and not _CITE.search(llm_draft):
                return done(Result("clarify", llm_draft, "provider_missing", retrieved=retrieved))
            stage("Checking citations")
            outcome = checked(llm_draft)
            if outcome == "insufficient":
                return decline("insufficient", retrieved=retrieved, provider_used=prov or "")
            if isinstance(outcome, str):
                print(f"[teleassist] draft failed citation check, using extractive answer: {llm_draft[:500]!r}")
        else:
            outcome = "no_llm"
        if isinstance(outcome, str):
            # the model's draft was unusable: answer with the source text itself, which always matches its source
            outcome = checked(generate_extractive(q, relevant))
            if isinstance(outcome, str):
                return decline(outcome if outcome != "no_llm" else "citation_check",
                               retrieved=retrieved, provider_used=prov or "")
        clean, valid = outcome

        # number the citations [1], [2] in order of first use
        order = list(dict.fromkeys(valid))
        clean = re.sub(r"\[([A-Z0-9\-]+)\]", lambda m: f"[{order.index(m.group(1)) + 1}]"
                       if m.group(1) in order else "", clean)
        clean = re.sub(r"(\[\d+\])(\s*\1)+", r"\1", clean).strip()
        if prov and not general:
            if all(h.meta.get("provider") == "All" for h in relevant if h.source_id in order):
                clean = (f"*These are TRAI rules, so they apply to {prov} exactly as to every operator.*\n\n" + clean)
            if prov in OFFICIAL_HELP:
                clean += f"\n\n**{prov} support:** [{OFFICIAL_HELP[prov]}]({OFFICIAL_HELP[prov]})"
        if general:
            clean = "**General guidance from the operators' official pages:**\n\n" + clean + "\n\n" + ASK_PROVIDER
        return done(Result("answer", clean, "general" if general else "grounded", _sources_for(order, relevant, q),
                           retrieved, prov or ""))
