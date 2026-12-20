# Pantry

A chat-first cooking assistant that suggests recipes from what you have at home, and shows every step it took to get there.

All eleven milestones in the handoff are built. The web collector's search call is the one part not yet run for real, because it needs a search key and a list of allowed sites.

Last evaluation, on 20 December 2026 with `deepseek-flash`, one run of each of the 18 cases per mode. The prompt was corrected after an earlier run of the same cases, so treat these as a check and not as proof on new questions. One sentence about notes and poor matches was added to the prompt after this table was made. Questions with no good match, such as sushi, are the weak spot: the model tends to invent a dish, and the checks then fail it.

| Mode | Passed first time | Passed after one repair | Excluded ingredient used | Average tokens in |
| --- | --- | --- | --- | --- |
| `no_context` | 15 | 16 | 0 | 812 |
| `full_context` | 9 | 15 | 0 | 12,712 |
| `vanilla_rag` | 7 | 17 | 0 | 2,867 |
| `advanced_rag` | 14 | 17 | 0 | 2,482 |

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/) and Node 22. uv downloads Python 3.12 if you do not have it.

```bash
docker compose up -d
make dev
```

Open http://localhost:5173. The backend is on http://localhost:8000, with API docs at `/docs`.

`make dev` copies `.env.example` to `.env` if there is no `.env`, installs packages and runs migrations. PostgreSQL is on host port 5433, so it does not clash with one already on 5432.

| Command | What it does |
| --- | --- |
| `make dev` | Migrate, then run the backend and frontend |
| `make migrate` | Start the database and create or update the tables |
| `make seed` | Migrate, then load everything in `corpus/` |
| `make test` | Migrate, then run the backend tests |

The tests use the development database and roll back what they write.

## Recipes and guides

`make seed` loads `corpus/recipes/*.json` and the Markdown and PDF files in `corpus/references/`. It prints each source with its id, what it created, and any file it skipped with the reason. `GET /sources/{id}/chunks` shows the chunks made from one source.

- The first run downloads the embedding model.
- Running it again creates nothing new. An edited file updates its recipe in place, matched on `origin`.
- Deleting a file does not delete its recipe from the database.
- Files in `corpus/recipes/_review/` are never loaded.
- Other names for an ingredient live in `ALIASES` in `backend/ingest/normalize.py`. Chicken cuts are aliases of `chicken`, so "I have chicken" matches a recipe that asks for thighs.
- Salt, black pepper and water are marked `optional` in the starter recipes, and so is cooking oil except for deep frying. They do not count as missing, because people rarely list them.

## Set the model

Put your provider key in `.env` as `LLM_API_KEY` and restart `make dev`. `LLM_BASE_URL`, `LLM_MODEL` and `LLM_EXTRA_BODY` choose the provider. The price settings are only for the cost estimate.

## How a question runs

`POST /ask` runs eight stages in `backend/rag/pipeline.py` and streams one event per stage. Each stage's data has the same shape as the `query_runs` column it is saved in, so a live run and a saved run look the same in the Inspector.

- **Intent.** The model reads the message. If its reply cannot be read twice, or it cannot be reached, code matches the known ingredient names instead. This replaces the handoff's fallback of searching with the raw message, which would also search for what the person lacks.
- **Pantry.** The message wins over the saved pantry when they disagree.
- **Relevance** is the fused score divided by the best one, so the top search result has relevance 1. The weights are `WEIGHT_RELEVANCE`, `WEIGHT_COVERAGE` and `WEIGHT_PREFERENCE`.
- **Validation** runs six checks and allows one repair. It finds ingredients by the names in the database and in `ALIASES`, so a step that uses a food Pantry has never heard of is not caught. `DIFFERENT_FOODS` lists names such as "sweet potato" that must not count as "potato".
- **Follow-up.** Send `previous_run_id`. The stored recipe behind the last answer is kept as `S1`.
- A failed run is saved too, with the reason in `usage.error`.

To show the honey swap, start with a message that has honey, such as "I have chicken, plantains, sesame seeds, spring onions and honey. I want something sticky." Then send "I don't have honey. Can I still make this?" After the demo message itself there is nothing to swap, because its best recipe has no honey.

## Scripts

Run these in `backend/`.

| Command | What it does |
| --- | --- |
| `uv run python -m scripts.replay 17` | Print a saved run, with no model call |
| `uv run python -m evaluation.runner` | Run all 18 cases in all four modes, and write the raw results to `evaluation/results/`. Add case ids to run only those |
| `uv run python -m scripts.collect_recipes` | Collect recipes from the web into `corpus/recipes/_review/` |

The collector fetches only the sites in `allowed_sites` in `scripts/collect_queries.json`. That list is empty until someone has checked that a site's terms permit reuse. It also follows `robots.txt`. Search uses the Brave Search API behind one function, `web_search`, until a provider is chosen. You can skip search by passing page addresses.

## Verified

Checked against the current documentation on 20 December 2026.

**DeepSeek** ([pricing](https://api-docs.deepseek.com/quick_start/pricing), [JSON output](https://api-docs.deepseek.com/guides/json_mode))

- The model name is `deepseek-flash`, at `https://api.deepseek.com`. `deepseek-v4-pro` is the larger option.
- The context is 1M tokens, with up to 384K tokens of output.
- `deepseek-flash` costs $0.15 per 1M input tokens and $0.60 per 1M output tokens off-peak, and double that at peak. Peak is 01:00 to 04:00 and 06:00 to 10:00 UTC, Monday to Friday, except Chinese public holidays. Cached input is cheaper.
- `response_format={"type": "json_object"}` is supported. The prompt must contain the word "json" and an example. The reply can come back blank, so the caller must handle that.
- Thinking mode is on by default. `LLM_EXTRA_BODY` in `.env.example` turns it off with `{"thinking": {"type": "disabled"}}`.

**sentence-transformers** 6.3

- `encode_document` and `encode_query` are the current methods, with `normalize_embeddings=True`. The model ships with empty prompts, so the query prefix has to be passed explicitly.

**pgvector** ([pgvector-python](https://github.com/pgvector/pgvector-python))

- The column is `mapped_column(VECTOR(384))`, from `pgvector.sqlalchemy`.
- The index is `Index(..., postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"})`.
- Alembic autogenerate does not add the import for `VECTOR`, so add it to the migration by hand.

**bge-small-en-v1.5** ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5))

- The query prefix is optional in v1.5, and is recommended when short queries search longer passages. That is our case, so queries use `Represent this sentence for searching relevant passages: `. Stored chunks never get a prefix.
- Count chunk tokens with the model's own tokenizer (`BertTokenizer`), including its two special tokens. The limit is 512.

## Known limits

- The embedding model is English-focused. Pidgin and local ingredient names have not been tested.
- There is no allergen data, so dietary rules cannot be enforced yet.
- Adapted recipes are generated, not tested. Validation checks consistency, not food safety.
