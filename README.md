# Job Compass

Job Compass is a FastAPI service for early-career job search. It combines a refreshable jobs index, profile-aware ranking, and a career agent that can search the catalog and remember recent turns.

The bundled catalog contains 18 fictional listings with placeholder links. The résumé used to scope the project is outside the repository. Start with a sample profile containing Python, FastAPI, SQL, Embeddings, and OCR.

## Run locally

Requires Python 3.12 with SQLite FTS5.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m compass.ingest fixtures/jobs.json
python -m uvicorn compass.api:app
```

Open [the interactive API docs](http://127.0.0.1:8000/docs), create a session, and paste its ID into the chat route. This sequence also works from a terminal:

```sh
base=http://127.0.0.1:8000
sid=$(curl -fsS "$base/sessions" -H 'Content-Type: application/json' \
  -d '{"skills":["Python","FastAPI","SQL","OCR"],"kind":"internship"}' |
  python -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')
curl -fsS "$base/sessions/$sid/chat" -H 'Content-Type: application/json' \
  -d '{"message":"Find document question answering and PDF citations"}'
curl -fsS "$base/sessions/$sid/chat" -H 'Content-Type: application/json' \
  -d '{"message":"What about remote?"}'
curl -fsS "$base/search?session_id=$sid" -H 'Content-Type: application/json' \
  -d '{"query":"Python FastAPI","city":"Gurugram","limit":3}'
```

Use `PUT /sessions/{session_id}/profile` to replace the profile and `GET /health` to check the number of indexed jobs. A search request can override individual profile filters. A remote listing’s city is its associated office, so omit a city to search remote listings across offices.

## Enable model-backed search and chat

Set `OPENAI_API_KEY` through your shell or secret manager. The default chat model is `gpt-4.1-mini`. Set `CHAT_MODEL` to change it. Set `EMBEDDING_MODEL=text-embedding-3-small` to enable semantic retrieval, then reimport the catalog and restart the API with the same configuration. `OPENAI_BASE_URL` can point to a compatible endpoint that implements tool calls, strict JSON schema, and embeddings. The provider receives the profile preferences, the recent conversation, and relevant job text. Use sample data while demonstrating the project.

Without credentials, the API uses SQLite full-text search and a deterministic reply. Chat responses include `engine` so clients can distinguish model-backed answers from offline and fallback answers. `tools_used` lists the executed retrieval step.

## Search, memory, and index refresh

- SQLite FTS5 retrieves candidates by BM25. With embeddings enabled, a dense retriever scores filtered jobs by cosine similarity. The ranker fuses both lists by reciprocal rank, then adds a bounded boost for required skills present in the profile.
- SQL filters constrain candidates before ranking. Match cards return canonical listing facts, matched skills, and skills to review. The current rank is a relative score.
- The model can call a bounded, read-only search tool before returning a structured answer. Citation IDs are validated against jobs returned during that turn. Canonical listing fields come from SQLite. The free-form answer still needs factual evaluation.
- SQLite stores profiles and turns across restarts. The model receives up to four prior turns. The offline path handles simple follow-up filters and keeps the recent topic in context.
- Run `python -m compass.ingest path/to/snapshot.json` to add, update, and expire listings in one atomic refresh. Use the fixture as the JSON shape. Jobs missing from the snapshot are removed. Unchanged embedding inputs are reused when the listing payload and embedding model match. Readers see either the previous index or the complete replacement. Run one snapshot importer at a time.

## Run evaluations

```sh
python -m unittest discover -s tests -v
python -m compass.evaluate
python -m compass.evaluate --live
```

### Live Gemini evaluation

I tested `gemini-3.5-flash-lite` with `gemini-embedding-001` on
8 labeled queries over 18 fictional job listings. Hybrid search raised
Recall@5 from 0.9583 to 1.0000 and nDCG@5 from 0.9707 to 1.0000.
MRR@5 was 1.0000 for both approaches.

All 3 live agent cases passed. The agent called `search_jobs`, carried
the search topic into a remote-only follow-up, and returned an empty
list when no listings matched.

Run the last command only with a configured model provider. Set `EMBEDDING_MODEL` as well to compare hybrid against the lexical baseline on the same queries. The evaluator checks tool use, expected evidence, remote filters and the no-result path. The integration tests exercise structured output and unsupported citation fallback with a scripted provider.

| Fixture retrieval metric | Offline lexical baseline |
| ------------------------ | -----------------------: |
| Recall@5                 |                   0.9583 |
| MRR@5                    |                   1.0000 |
| nDCG@5                   |                   0.9707 |

These scores describe eight labeled queries over the bundled fictional catalog. For a live model review, inspect whether each claim about requirements, location, compensation, or fit is supported by the cited listing. Expand the benchmark with anonymized search queries and negative cases before using scores to claim real-world quality.

## Run in Docker

```sh
docker build -t job-compass .
docker volume create compass-data
docker run --rm -v compass-data:/app/data job-compass python -m compass.ingest fixtures/jobs.json
docker run --rm -p 127.0.0.1:8000:8000 -v compass-data:/app/data job-compass
```

If your network uses a custom TLS CA, pass its bundle with
`docker build --secret id=pip_ca,src=/path/to/ca-bundle.pem -t job-compass .`.

Pass provider settings to both Docker runs if enabling embeddings. This demo is designed for a local instance. It uses unguessable session IDs as bearer capabilities, a single SQLite volume, and exact dense retrieval. To grow the catalog and run a public pilot, move the dense index to a filtered ANN store, add authenticated accounts and data deletion, put limits around model usage, and instrument search latency and fallback rates. User adoption and a public deployment are outside the verified results.

## Elip portfolio demo

1. Create an internship profile with Python and OCR. Search for document question answering, then ask for remote options.
2. Show two profiles producing a different order for the same search. Explain why skill overlap changes the rank.
3. Remove a listing from a copy of the snapshot and reimport while the service runs. Repeat the search to show the inactive listing disappearing.
4. Run the evaluation and explain how you would determine whether embedding retrieval improves paraphrase queries. Show a failed citation being rejected in the integration tests.

Suggested résumé bullet after reviewing the code and running the demo:

> Built a FastAPI job recommendation service with profile-aware ranking, persistent conversation history, and a tool-calling agent with validated job citations. Added atomic catalog refreshes and measured 0.958 Recall@5 across eight labeled queries on a synthetic jobs dataset.
