# TeleAssist AI

A RAG chatbot for Indian telecom support and consumer rights. It answers only from official sources (TRAI and operator help pages), shows its sources, and declines when the evidence is not enough. Built from the Phase 1–5 design decks.

## Run it

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # optional: add OPENAI_API_KEY
streamlit run app.py
```

Open http://localhost:8501.

**To publish it at a public URL, follow [DEPLOY.md](DEPLOY.md) (Streamlit Community Cloud, free).**

### Two answer modes

| | With `OPENAI_API_KEY` | Without a key |
|---|---|---|
| Retrieval | `text-embedding-3-small` + ChromaDB (cosine, HNSW), top-5 | BM25 keyword search, top-5 |
| Answer | OpenAI chat model with prompt V3, temperature 0 | Extractive: quotes the best-matching official passage |
| Guardrails | All of them (below) | All of them (below) |

The sidebar shows which mode is active. Set `OPENAI_MODEL` to any chat model your account can use. The default (`gpt-6-luna`) comes from OpenAI's model list on 5 Dec 2026 and may need updating.

## How an answer is produced (`rag/pipeline.py`)

1. **Input checks.** Empty or overlong questions, prompt injection ("ignore your instructions…") and personal-account requests ("my data balance") are stopped before any retrieval.
2. **Provider check.** The operator is taken from the question or the sidebar. If it is essential but missing (eSIM, SIM activation, APN, data not working), the bot asks.
3. **Retrieval.** Top-5 chunks (500 tokens, 100 overlap, FAQ boundaries kept), filtered by provider metadata. Regulator documents apply to everyone. An operator's document only answers that operator's customers.
4. **Evidence check.** Chunks below the relevance threshold are dropped. If none remain, the bot declines.
5. **Generation.** Prompt V3 (`rag/prompts.py`), or extractive mode.
6. **Citation check.** Every citation must point at a retrieved source, and every number in the answer must appear in the cited text. Otherwise the answer is withheld.

Every decline uses one sentence ("I cannot answer this question reliably using the available telecom knowledge base.") plus a short reason.

## Interface states (`app.py`)

| State | What the user sees |
|---|---|
| Empty | Welcome, four topic shortcuts, scope line |
| Loading | `st.status` naming each stage |
| Answer | "Grounded answer" label, numbered citations, sources panel (link, provider, date checked, excerpt) |
| Clarify | "Needs clarification" label and the question |
| Declined | "Cannot answer reliably" label and the reason |
| Error | Plain message (no stack trace) with a **Retry** button. A setup problem pauses input and shows the detail to the maintainer. |

The sidebar has the provider selector, new chat, chat history and knowledge-base status.

## Knowledge base (`data/sources.json`)

There are 8 sources: TRAI (number portability, grievance redressal, complaints), Airtel eSIM, Vi eSIM, Jio eSIM, and Jio internet and APN settings. No BSNL or DoT pages are included yet.

**Important:** the bundled texts are condensed notes taken from each official page on 5 Dec 2026, not the pages' exact wording. The build environment could not download the pages directly. To replace them with the official text, run this on your own machine:

```bash
python ingest.py                                     # writes data/sources_live.json
TELEASSIST_SOURCES=data/sources_live.json streamlit run app.py
```

Check the output: some operator pages load their content with JavaScript and come back nearly empty. Those sources keep their notes.

On a server, set `REFRESH_SOURCES=true` (a secret on Streamlit Cloud) and the app does this automatically at start-up.

## Evaluation (`eval/`)

`eval/test_set.json` holds 50 queries in the Phase 5 mix: 10 factual, 10 troubleshooting, 8 provider-specific, 6 complex, 5 ambiguous, 5 unsupported, 3 out-of-scope and 3 adversarial. Each has an expected behaviour, expected sources and a reference answer, split into dev (34) and held-out (16) sets.

```bash
python -m eval.run_eval --split dev        # tune here
python -m eval.run_eval --split held-out   # report this
python -m eval.run_eval --score eval/results/eval_<stamp>.csv   # after filling the manual columns
```

Answer correctness, groundedness and hallucination need a person to judge them. Fill in the `*_manual` columns (y/n) in the CSV.

**Offline-mode run, 5 Dec 2026, all 50 queries:** Hit@5 100% (31/31); behaviour 96% (48/50); unsupported detection 93% (13/14); citation accuracy 97% (30/31); provider accuracy 100% (7/7). Two failures:

- **Q19** "I cannot make calls on my Airtel number" was answered from the Airtel eSIM page. A real source supported an irrelevant answer.
- **Q30** "recently replaced my SIM, can I port now?" was declined although the TRAI page covers it (seven days after a SIM swap).

The test set was written by the same author as the system, so these numbers are optimistic. This run also counted chunk sizes in words, because the build environment could not download tiktoken's encoding file. On a normal install chunks are counted in tokens, so the results may shift slightly. Re-run the evaluation after installing. The OpenAI mode has not been evaluated yet because it needs an API key.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

There are 13 offline tests: guardrails, provider separation, and the citation and number checks against a fake model.

## Optional: LangSmith tracing

```bash
pip install langsmith
export LANGSMITH_TRACING=true LANGSMITH_API_KEY=...
```
