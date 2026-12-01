# jordannedyck-ai

[![CI](https://github.com/jordanne-dyck/jordannedyck-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/jordanne-dyck/jordannedyck-ai/actions/workflows/ci.yml)

The retrieval backend and evaluation harness for **jordbot**, the chat assistant on [jordannedyck.com](https://jordannedyck.com). Hiring managers ask it about my work, and it answers from a knowledge base of my own record, citing the source of each claim.

I run it as a product, not a demo. Every change to the prompt, the index or the model goes through an eval set before it ships. Every answer in production is labelled for grounding, safety and cost.

This repo holds the Python side: the knowledge-base indexer, the answer engine served at `/chat`, the `/search` API, an MCP server, and the eval harness. The site sends each chat turn to `/chat`, and the eval runners import the same engine, so what is tested is the code that answers visitors. The chat interface, the production route and the monitoring dashboard are in [jordannedyck-ai-web](https://github.com/jordanne-dyck/jordannedyck-ai-web).

## What it does

- **Answers questions about my work** from my own record, streamed. Follow-ups such as "how was that measured?" are rewritten into standalone questions first.
- **Says when the record does not cover something**, instead of guessing.
- **Cites a source for every claim.** The citations are checked against the retrieved chunks, then stripped before the visitor sees the answer.
- **Labels every answer** for grounding, moderation and topic, and for prompt injection and prompt leaks. Emails and phone numbers are redacted before anything is stored.
- **Collects visitor feedback**: thumbs up or down, with an optional note on a thumbs-down.
- **Shows public metrics** at `/dashboard`: volume, latency, spend and how often search finds a match.
- **Gives me an admin view**: every conversation, anomaly alerts, and a "what to fix" list built from real questions.
- **Turns real questions into eval cases**, so the eval set grows from what visitors actually ask.
- **Can be searched by an AI agent** through an MCP server.

## How a question gets answered

```mermaid
flowchart LR
    KB["Knowledge base<br/>Markdown, ~160 chunks"] --> EMB["embed_knowledge_faiss.py"]
    EMB --> IDX[("FAISS index")]
    V["Visitor question"] --> SITE["Site route<br/>input checks, signed turns"]
    SITE --> RW["/chat, engine/<br/>query rewrite: gpt-4o-mini, follow-ups only"]
    RW --> S["Search<br/>embeddings and BM25"]
    IDX --> S
    S --> A["Answer<br/>gpt-4o, streamed, cited"]
    A --> V
    A --> LOG[("Postgres chat_events<br/>PII redacted")]
    LOG --> LAB["Labels: moderation,<br/>off-topic, grounding judge"]
    LAB --> DASH["Dashboard"]
    IDX --> MCP["MCP server<br/>search_experience tool"]
```

1. **Index.** Each knowledge-base file is split on explicit chunk markers. Each chunk carries YAML metadata (id, priority, weight), gets a `[category] [title] [id]` prefix, and is embedded with `text-embedding-ada-002`. A chunk marked `index: false`, or weighted below 0.3, is left out of the index.
2. **Rewrite.** On a follow-up turn, gpt-4o-mini turns "how was that measured?" into a standalone query. It has a 2.5-second budget. On a timeout, error or unusable output it falls back to the visitor's own words. A first turn skips the rewrite.
3. **Retrieve.** `/search` ranks the whole corpus two ways: by embedding similarity and by BM25 keyword match. The top 3 slots go to the embedding ranking. The rest are filled by reciprocal rank fusion of the two. It keeps at most 3 chunks per source file, and returns the top 5 with an `index_version` fingerprint. Any change in answer quality can then be traced to a specific reindex.
4. **Answer.** gpt-4o answers from those chunks only, cites chunk ids, and says plainly when the record does not cover something.
5. **Monitor.** Every turn is logged with visitor emails and phone numbers redacted. It is then labelled by a moderation check, an off-topic check, and a judge that asks whether each claim in the answer is supported by the retrieved chunks.

## Evaluation

The harness answers one question before anything ships: is this version better, and how do we know? **[EVALS.md](EVALS.md)** has the full account: results, ranges, the decisions the evals drove, and what is left to human judgement.

[`eval_set.json`](eval_set.json) holds 109 cases:

| Group | Cases | What they test |
|---|---|---|
| Core questions | 34 | The questions a hiring manager actually asks, each mapped to a requirement (R1–R15) from a real Staff PM posting at Wealthsimple |
| Regression cases | 31 | One per defect found in testing, each tagged with a failure type |
| Multi-turn conversations | 12 | Follow-ups, repeated examples, and a forged assistant turn (prompt injection through the chat history). The end-to-end runner also replays them through the site, sending each answer back with the signature the site gave it, so the site's own follow-up handling is tested, not just the prompt |
| Role-theme cases | 26 | What 26 other PM postings ask for most: AI shipped to production, platforms and APIs, payments, zero to one, plus "What does Jordanne do?" and ten questions on how this site was built and run |
| Career timeline cases | 6 | Four career-overview questions, where the site skips the model and shows my own short lead around an animated timeline; the end-to-end runner checks that exact text and the timeline arrive. Plus two career questions that came back from dev with no citations, which still go through the model. For "Where did Jordanne work before DECIEM?" the end-to-end runner also checks the timeline arrives marked to show every time, since the site now shows it from the question |

Only the 34 core questions form the series that runs are compared on. The other cases are held outside it so it stays comparable: each runner takes them with `--set additive`, `--set theme` or `--set timeline` and writes them to their own results file, never into the series file. The exception is the end-to-end runner: its full run, the one the release gate takes, asks every case through the live site; `--set` there asks one set alone.

There are 8 tier-1 checks, and a release needs all of them to pass, unless I sign a failure off as a known defect against a measured rate (added 2026-11-17). One fails any answer that guesses at her work ("she likely focuses on") instead of stating it. Tier 2 measures quality, including whether every figure appears in the sources and whether first answers and follow-ups cite one. Tier 3 is my own blind scoring on a five-part rubric. Retrieval is scored as recall@5 and MRR per question, and every comparison carries a 95% range, so a gap inside the noise is reported as noise.

What the evals decided, in brief:
- **The answering model, twice.** gpt-4o scored highest in the second blind round (4.76 of 5), but all gaps to Sonnet 5.5, Flash and Opus 5.5 were inside the noise. It stays on quality-first grounds, not on a measured lead.
- **Follow-ups that cited nothing** became check T2.7 and a query rewrite. The rewrite did not close it for gpt-4o; a cite reminder did in testing. First answers then started citing nothing too, after a prompt change: gpt-4o left none of 285 stored first answers uncited before it and 14-18% after. That became check T2.14.
- **A false claim in the knowledge base** was found by blind scoring and removed.
- **Newer embedding models** ranked worse than ada-002 here, because chunks titled with my name crowded their top results. ada-002 stays.

What the results taught me, and the ideas I tested and dropped, are in **[DECISIONS.md](DECISIONS.md)**.

The harness and the site share one answer pipeline, `engine/`. After the move into it, the single-turn eval repeated the previous release run exactly: 35 of 36 answers passed every check, with the same chunks retrieved for all 36. `run_e2e.py` checks the index and the prompt against the live route before its first paid call. `selftest.py` runs in CI and fails when this README's case counts, models, timeouts or ranking limits no longer match the code.

## Operating it

- **Safety.** The phone number is kept out of what the AI returns. Every eval run checks answers for private names, and runs the injection cases. A request for the bot's own prompt gets a fixed reply on the site, with no model call, because every prompt rewrite that fixed it broke the false-claim case. The end-to-end runner checks that exact reply; the eval still sends the request to the model, to measure the prompt's own refusal as a backstop. That refusal still ends on an offer of help, which fails the voice check; the cause is open. The site signs every answer it sends. An earlier answer sent back without a valid signature is dropped before the model sees it, so a forged turn in the chat history never reaches the answer.
- **Cost.** `/search` caps query length and result count, because each query is a paid embedding call. Eval runners record the cost of every call.
- **Traceability.** `/health` reports chunk count, index size, the index fingerprint, the embedding model and whether the OpenAI key works. The indexer records its model next to the index; the server embeds questions with that model and refuses to start on an index whose vectors do not match it.
- **Release gate.** A prod release or index promotion cannot merge without an evidence file from `release_gate.py`: full single-turn and multi-turn runs on the exact prompt and index going out, and two end-to-end runs on dev, one asking every single-turn case (the 34 core questions, the additive, theme and career timeline cases) and one replaying every multi-turn conversation, every failing check signed off by me, per run, a QA list done on dev, and this README, EVALS, DECISIONS, COVERAGE and the site's README brought up to date, read and approved by me. A tier-1 failure passes only if it is a checker miss, or text the site never sends that the end-to-end run checked on dev. A run counts for an index only by the `index_version` its answers recorded, never by its filename, and only while its results file still holds the answers its history line was written from. The site reports the index behind each answer, and the end-to-end runs record it per answer, every turn of a conversation included, so a run with any answer from another index, or from a site too old to report one, does not count. CI in the site repo re-checks the file; rollbacks need none.
- **Deployment.** Containers are built in-cluster with Shipwright from a UBI9 multi-stage `Containerfile`. Argo CD deploys to OpenShift from git. The index lives on a persistent volume, not in the image.
- **Supply chain.** Dependencies are pinned in `uv.lock`, and CI fails if `pyproject.toml` and the lock disagree. CI runs ruff, the selftest, gitleaks over the full history, and Trivy, with high and critical findings that have a fix failing the build. GitHub Actions are pinned by commit; ruff, uv and gitleaks by version, and the uv image by digest.

## Tech stack

| Layer | Tools |
|---|---|
| Retrieval API | Python 3.11, Flask on gunicorn, FAISS, OpenAI embeddings |
| Chat and monitoring | Next.js, TypeScript, Vercel AI SDK, Postgres ([web repo](https://github.com/jordanne-dyck/jordannedyck-ai-web)) |
| Models | gpt-4o (answers), gpt-4o-mini (query rewrite, grounding judge); Claude and Gemini models in comparison runs |
| Agent access | MCP server exposing a `search_experience` tool |
| Infrastructure | OpenShift, Argo CD, Shipwright, GitHub Actions, Trivy, uv |

## Repository layout

```
api_server.py                 /search, /chat (one chat turn from engine/, the site's answer path) and /health
scripts/embed_knowledge_faiss.py   builds the FAISS index from the knowledge base
mcp_server/server_faiss.py    MCP server over the same index
engine/                       the answer pipeline: prompt, fixed replies, follow-up rewrite, context layout, model call,
                              citations and sources, project card, timeline card, live-answer labels, cost
scripts/engine_parity.py      engine/ against the site's own TypeScript, on every saved answer
scripts/ledger_lint.py        fails when a figure in the knowledge base or the fixed texts has no row in the fact
                              ledger; the knowledge-base commit hook runs it and skips the reindex on a failure
EVALS.md                      how jordbot is evaluated, with results and decisions
DECISIONS.md                  what the results taught, and rejected ideas with their evidence
eval_set.json                 eval cases, requirements and check definitions
coverage_report.py            cases per role theme and per requirement, writes COVERAGE.md
run_eval.py  run_e2e.py  run_models.py  citation_checks.py  selftest.py
run_metrics.py                headline metrics; writes eval_history/ (runs, retrieval scores, judge agreement; trend chart)
bootstrap_ci.py               confidence ranges on pass rates and blind scores; is a gap noise?
judge_agreement.py            does the grounding judge agree with the blind human scores?
analyse.py                    a run against the last comparable one: regressions, weakest checks, outliers
release_gate.py               the evidence a prod release needs: full runs, sign-offs, QA, docs
judge_check.py                named cases and re-judging for the grounding judge (judge_cases.json)
Containerfile  pyproject.toml  uv.lock
```

## Running it locally

The knowledge base is private and not in this repo. The code, eval set and harness are, and the selftest runs without it.

```bash
uv sync --frozen
uv run python selftest.py          # no API key needed
```

With a knowledge base in `knowledge-base/` and `OPENAI_API_KEY` in `.env`:

```bash
uv run python scripts/embed_knowledge_faiss.py   # build the index
uv run python api_server.py                      # http://localhost:5000
```

```
POST /search   { "query": "string", "n_results": 5 }
POST /chat     { "messages": [{ "role": "user", "content": "string" }] }   streams newline-delimited JSON
GET  /health
```

To use the MCP server with Claude, install `mcp` and add it to your Claude config:

```json
{
  "mcpServers": {
    "jordanne-resume": {
      "command": "python",
      "args": ["mcp_server/server_faiss.py"]
    }
  }
}
```
