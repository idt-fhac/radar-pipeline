# radar-pipeline

Data pipeline of the RADAR project: reproducible, LLM-based extraction of decision criteria and their salience weights from online discussions (YouTube, Reddit) as a basis for multi-criteria decision analysis (MCDA).

Developed at the Institute of Data-Driven Technologies (IDT), FH Aachen.

**Data protection:** this project processes public posts of people who do not know about it. See [PRIVACY.md](PRIVACY.md) for what we collect and how to object.

> **Status:** early development. Collection (YouTube), sampling, LLM annotation runs and a local tool for human annotation are implemented and available via the `radar` command. Mapping (embeddings and clustering) is implemented as a library function without a CLI command yet. Of the analysis, the quote fidelity of runs (`radar quotes`) and the comparison of runs with each other (`radar compare`) exist so far; weights and time series are in progress.

## Purpose

The pipeline is a research tool. It collects public discussions on a topic, extracts the criteria people use to justify their stance, unifies them into a shared vocabulary and derives salience weights from them. Every result is traceable to its inputs, so that runs can be repeated and compared (e.g. different models, prompts or sources).

**Non-goals:** no web interface for results, no real-time processing, no analysis of individual persons. (A local annotation tool for human annotators is part of the project.)

## Pipeline stages

| Stage | What it does | Main tables |
|---|---|---|
| Collection | Fetches videos/threads and their comments for a search query (YouTube implemented, Reddit planned) | `search_query`, `collection_run`, `finding`, `container`, `post`, `snapshot` |
| Sampling | Freezes a cleaned set of posts as input for annotation | `sample`, `sample_post` |
| Annotation | Extracts criteria per post, by an LLM or a human annotator | `annotation_run`, `llm_run`, `human_run`, `batch`, `annotation`, `criterion_mention` |
| Mapping | Embeds criterion labels and clusters them into canonical criteria | `embedding_config`, `embedding`, `mapping_run`, `criterion`, `assignment` |
| Analysis | Computes from the stored data and stores nothing: quote fidelity per run and agreement between runs (implemented), salience weights and time series as SQL views (planned) | — |

The full data model with diagrams is documented in [docs/data-model.md](docs/data-model.md).

## Design principles

1. **Raw data is append-only.** Collected data is never overwritten; repeated collection adds new snapshots.
2. **Every derived result knows its origin.** Runs store model, prompt version, parameters and the Git commit (`code_version`) they were produced with.
3. **Humans and LLMs annotate in the same structure**, so agreement between runs and between human and model is computed the same way.
4. **Stages only communicate through the database.** Source adapters (YouTube, Reddit) translate into a common model.
5. **Store what is expensive, non-deterministic or a research decision; compute everything else.**

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- SQLite as database (single file under `data/`)
- SQLAlchemy 2.x (ORM) for models and writes; analyses as SQL views
- Alembic for schema migrations
- LLM access through exchangeable backends: the OpenAI Python SDK for OpenAI-compatible APIs (KI:connect.NRW, IDT) and the Anthropic SDK for the Claude API
- Flask for the local annotation tool (one static page, no build step, nothing loaded from the internet)
- Embeddings from an OpenAI-compatible API or a local sentence-transformers model (F2LLM); UMAP to reduce their dimensions, scikit-learn (HDBSCAN, agglomerative) to cluster them
- NumPy and SciPy for the agreement metrics (`scipy.optimize.linear_sum_assignment` for the matching of labels)
- pytest; the tests use temporary databases and faked APIs

## Setup

```bash
git clone https://github.com/idt-fhac/radar-pipeline.git
cd radar-pipeline
uv sync
```

All settings live in `config.example.toml` with their defaults: collection (`[youtube]`), sampling (`[sampling]`), annotation (`[annotation]`), the annotation tool (`[annotation_tool]`), models and mapping. The models are configured there as well: `[llm]` for the annotation (one entry per provider, see [LLM providers](#llm-providers)) and `[embedding]` for the mapping (`backend = "local"` for a sentence-transformers model run on this computer, `backend = "openai"` for an OpenAI-compatible `/embeddings` endpoint). To change settings locally, create `config.toml` (ignored by Git) with only the values to change, under the same sections; everything else comes from `config.example.toml`. The LLM provider and everything in its entry that shapes a request are stored with every run; the embedding provider and model are part of `embedding_config.model`, so different deployments never share cached embeddings. What is embedded per criterion is a named pattern in `[embedding.templates]` (placeholders `{topic}`, `{label}`); `[mapping]` holds the defaults of the mapping: UMAP projection before clustering, the method (`hdbscan` or `agglomerative`) with its options and the naming of criteria (`centroid` or `frequent`). Every value a mapping run uses is stored in `mapping_run.params`.

Create a `.env` file in the repository root (never commit it):

```
YT_API_KEY=...      # YouTube Data API v3
IDT_API_KEY=...     # LLM API of the IDT (default provider)
KI_API_KEY=...      # KI:connect.NRW (alternative provider)
ANTHROPIC_API_KEY=... # Claude API (only for runs with --provider anthropic)
SALT_HEX=...        # key for pseudonymisation, e.g. python -c "import secrets; print(secrets.token_hex(32))"
```

There are two databases: `data/radar-test.db` (default, for development and test runs) and `data/radar.db` (production). Production has to be chosen explicitly:

```powershell
$env:RADAR_DB = "prod"          # PowerShell; stays set for this terminal
Remove-Item Env:RADAR_DB        # back to the test database
```

`SALT_HEX` must never change once real data has been collected, otherwise the same person gets a new pseudonym.

Create the database schema (once per database):

```bash
uv run alembic upgrade head
```

Run the same command again whenever new migrations arrive, for each database (test and production). A migration can also correct stored data: `271812c08c36` replaces video titles taken from the search results (HTML-escaped, mentions in plain text) by the titles stored with the video details.

After changing a model:

```bash
uv run alembic revision --autogenerate -m "short description"
# review the generated script in migrations/versions/
uv run alembic upgrade head
```

All paths (databases under `data/`, `prompts/`) are built from the repository root, so commands work from any directory.

Run the tests:

```bash
uv run pytest
```

The tests need no API keys and no `.env`: they work on temporary databases, with a fixed test key for the pseudonyms and with faked YouTube and LLM APIs. Tests that call the real LLM APIs are skipped unless `RADAR_LIVE_TESTS=1` is set.

## Usage

All stages are run with the `radar` command (`uv run radar --help`, `uv run radar <command> --help`).
`--db prod` selects the production database (default: test); `--sql` logs every SQL statement.

```bash
uv run radar collect "Elektroautos" "Verbrenner-Aus" --max-videos 10     # search YouTube, store videos and comments
uv run radar sample elektroautos-alle "Elektroautos"                     # load, filter, freeze (prints the attrition)
uv run radar subset elektroautos-llm elektroautos-alle 5000 --seed 42    # reproducible random subset
uv run radar subset elektroautos-human elektroautos-llm 200              # a subset of the subset
uv run radar run elektroautos-llm extraction_v3 --batch-size 50          # LLM annotation run
uv run radar resume 7                                                    # continue an aborted run
uv run radar runs                                                        # list runs
uv run radar show 7                                                      # results: stance, criteria, quotes
uv run radar quotes 7 --list                                             # quote fidelity (see below)
uv run radar compare 2 3 4 --tau-grid                                    # agreement between runs (see below)
uv run radar models kiconnect                                            # model ids of a provider
```

`run` options: `--provider idt|kiconnect|anthropic`, `--model`, `--temperature`, `--batch-size`, `--context text|text+video_title|text+video_title+parent`, `--thinking/--no-thinking`, `--json-mode/--no-json-mode`, `--max-rounds`, `--workers`. Unset options use the defaults of the config (`config.example.toml`, single values overridden by a local `config.toml`). Every command that stores something refuses to run with uncommitted changes in `src/`, `migrations/` or `uv.lock` unless `--allow-dirty` is given: the stored `code_version` would not describe the code and the library versions that actually ran.

### LLM providers

A run only sets four things about the model: which one, the temperature, whether it may reason before answering (`thinking`) and whether the server enforces a JSON answer (`json_mode`). How these reach an API is written in the provider's entry under `[llm.providers]` in the config, not in the code, so another model or API needs a new entry:

| Key | Meaning |
|---|---|
| `backend` | the kind of API: `openai` (OpenAI-compatible chat completions: IDT, KI:connect, vLLM, …) or `anthropic` (Claude API) |
| `base_url`, `key_env`, `default_model` | endpoint, name of the environment variable with the API key, model of a run that names none |
| `json_mode` | how a JSON answer is enforced: `json_object` (any valid JSON), `json_schema` (exactly the answer format of the prompts) or `none` |
| `fixed_temperature` (optional) | the API accepts no temperature: none is sent, runs are stored with this value and another one is refused |
| `thinking_on`, `thinking_off` (optional) | the request fields that switch reasoning on and off at this API; without one of them, a run asking for it is refused |
| `request` (optional) | request fields sent with every request, e.g. `max_tokens` and the effort for Claude |

```bash
uv run radar run elektroautos-llm extraction_v3 --batch-size 50                        # default provider (IDT, Qwen)
uv run radar run elektroautos-llm extraction_v3 --batch-size 50 --provider anthropic   # Claude Sonnet 5.5
uv run radar run elektroautos-human extraction_v3 --provider anthropic --model claude-haiku-5-5
```

Runs with different providers are not the same experiment with another model name, and the differences are stored with each run (`llm_run`):

- **Temperature.** The Qwen providers run at `temperature = 0.0`. Claude 4.7 and later accept no temperature below 1, so the entry `anthropic` has `fixed_temperature = 1.0`: such runs are stored with 1.0 and `--temperature` is refused. Repeated Claude runs therefore measure the noise at the API's default sampling, not at temperature 0.
- **JSON.** The Qwen providers guarantee valid JSON (`json_object`), Claude the exact answer structure (`json_schema`, built from the values the parser accepts).
- **Reasoning.** For Qwen the whole reasoning text is stored per batch, for Claude a summary of it; Claude Sonnet 5.5 cannot switch reasoning off completely (`thinking_off` only stops it before the answer).
- **`batch.raw_response`** has the shape of the provider's API: an OpenAI-style completion (`choices`, `usage.completion_tokens`) or a Claude message (`content` blocks, `usage.output_tokens`).

A run stores the provider's entry except `key_env` and `default_model` in `llm_run.params` and can only be resumed while that entry is unchanged. A missing API key or a setting the provider cannot fulfil is reported before the run is created.

In the code, `annotation/llm_client.py` is the only module the pipeline calls; it checks these rules and hands a plain request to a backend in `annotation/backends/`. A backend is a small class (`connect`, `list_models`, `complete`) around one SDK. Another kind of API needs one more such class and a branch in `create_backend`.

**Sampling.** `sample` takes the comments of a topic (replies included; `--include-root-posts` adds the videos themselves) and applies three filters in this order: posts without any letters, posts with fewer than `min_words` words, and duplicates (the earliest post per text is kept). Links and @-mentions count neither as letters nor as words, so a reply that starts with a mention is treated like the same text as a top-level comment. `--after`/`--before` are UTC unless the value carries an offset (`2026-01-01T00:00+01:00`), which is converted. The arguments and the number of posts left after each filter are stored in `sample.definition`.

**Context.** What the LLM gets besides a comment is the context strategy of the run: `text` (nothing), `text+video_title` (the title of the video as field `video`) or `text+video_title+parent` (for a reply also the comment it stands below, as field `antwort_auf`). On YouTube that is always the top-level comment of the thread; a reply to another reply names it only by a mention. The default is `text+video_title+parent`. The prompt has to explain the fields it gets: `extraction_v3` is `extraction_v2` plus the description of `antwort_auf`, so it belongs to the default; run `extraction_v1` or `extraction_v2` with `--context text+video_title`.

**Quote fidelity.** The prompt asks for quotes copied word for word from the comment. `quotes` prints per run how many criterion mentions have a quote and how many of these quotes really occur in their comment (exact string, as the annotation tool demands it from humans); `--list` prints the others next to their comment. Nothing is stored for this, the value is computed from `criterion_mention.quote` and `post.text`. It only tells that a quote was copied, not that it is complete or supports the criterion.

Prompts live in `prompts/` and are stored as prompt versions under their file name. A prompt that has been used in a run must not be edited; save changes as a new file (e.g. `extraction_v4.txt`).

### Comparing annotation runs

`compare` measures how far annotation runs agree: LLM with LLM (consistency), human with human (the level one can expect at all) and LLM with human (validity). It works on the labels the runs stored (`criterion_mention.label`) and needs no mapping run. It reads only: nothing is stored, every call computes the result afresh.

```bash
uv run radar --db prod compare 2 3 4                                   # three LLM runs, on the posts all three annotated
uv run radar --db prod compare 1 2 3 4 5 --tau 0.8 --tau-grid          # with two human runs: on the posts all five annotated
uv run radar --db prod compare 1 2 3 4 5 --embedding f2llm --out exports/compare.csv
```

All numbers of one call refer to the same comments: the posts every given run has annotated (their number is printed). Runs on different samples therefore meet on the intersection; to compare LLM runs on their whole sample, call the command with the LLM runs only. The runs must belong to the same topic.

**Level 1, detection:** does a comment have at least one criterion? On all common posts.

- Cohen's kappa per pair of runs: `κ = (p_o − p_e) / (1 − p_e)`, with `p_o` the share of comments both judged alike and `p_e` the agreement expected by chance from the two runs' shares of comments with criteria.
- Krippendorff's alpha (nominal) for all runs together, for the LLM runs and for the human runs: `α = 1 − D_o / D_e`, observed over expected disagreement, from the coincidence matrix of the ratings.
- The share of comments with criteria per run.

**Level 2, content:** the label sets A and B of two runs per comment, only for comments where at least one of the two has criteria.

1. Every distinct label is embedded once, as the mapping does it (`[embedding]` in the config, or `--embedding`/`--template`); embeddings already in the cache `embedding` are reused. Similarity is the cosine of the full vectors.
2. The labels are matched 1:1 so that the sum of the similarities is highest (`scipy.optimize.linear_sum_assignment`). A matched pair is a hit if its similarity is at least `τ`; `m` is the number of hits.
3. `precision = m / |A|`, `recall = m / |B|`, `F1 = 2m / (|A| + |B|)`, `Jaccard = m / (|A| + |B| − m)`. In a pair of an LLM and a human run the human is the reference B; between two runs of the same kind only F1 and Jaccard are reported, because precision and recall merely swap with the runs.
4. Without a threshold, in the style of BERTScore: `soft precision` = mean over the labels of A of their highest similarity to a label of B, `soft recall` the other way round, `soft F1` their harmonic mean.
5. `macro` is the mean of the values per comment, `micro` is computed from the summed hits and label counts (comments with many labels weigh more). Both are printed.

Special cases: a comment without criteria on both sides belongs to level 1 only. If one side is empty, F1 and Jaccard are 0; precision is undefined for an empty A and recall for an empty B (such comments are left out of the macro mean of that value). Labels repeated within a comment (case ignored) count once. Two similar labels on one side cannot both match the same label on the other.

**Level 3:** every pair of the given runs (also as a matrix), the mean over the pairs of a kind (`llm-llm`, `human-human`, `llm-human`), and for every value a confidence interval from a percentile bootstrap: the common posts are resampled with replacement (`bootstrap_repetitions` times, fixed `seed`) and everything is recomputed. `--tau-grid` adds a table of the threshold metrics for several values of `τ` (values given on the command line, or the grid of the config).

`τ` is not calibrated yet and the embedding model is not settled; both are parameters (`[comparison]` and `[embedding]` in the config, `--tau`, `--tau-grid`, `--embedding`, `--template`), and every output names what it was computed with: `τ`, embedding model and template, `code_version`, the run ids and the number of common posts. `--out results.csv` writes one row per pair and post (labels of both runs, the matched pairs with their similarity, the metrics of the comment) and `results.summary.csv` with every value of the summary and its interval in long format. Further options: `--repetitions` (0 = no intervals), `--seed`.

Embeddings that are not in the cache are computed on every call and not stored. With an API model that takes seconds; a local model on the CPU can take much longer (F2LLM as configured needed more than a second per label on a laptop, so minutes for a few hundred labels). A mapping run over the same runs with the same model and template fills the cache.

### Human annotation

Humans annotate the same samples as the LLMs, in a local tool that writes directly to the database:

```bash
uv run radar --db prod annotate elektroautos-human extraction_v3 --annotator Anna   # opens http://127.0.0.1:8765/
uv run radar --db prod export-human 12 exports/run-12.json                  # write a human run to a file
uv run radar --db prod import-human exports/run-12.json                     # read it into another database
```

`annotate` creates the human run for (sample, prompt, annotator) or continues it: the tool shows the comments that have no annotation in this run yet, one after the other. Stop it with Ctrl+C at any time and start it again with the same arguments to go on. Options: `--port`, `--no-browser`, `--allow-dirty`.

In the tool, mark a passage of the comment with the mouse (it becomes the quote), name the criterion, choose its sentiment and add it; a criterion without quote is possible. Choose the stance of the comment and save. "Keine Kriterien" stores an annotation without criteria, which is a result of its own and different from a comment not annotated yet. "Zurück" goes to the previous comment to correct it. Keys: `1`–`4` set the stance, `Enter` saves and moves on (inside the criterion field it adds the criterion).

- The prompt version is shown as guideline, with the topic inserted: humans read the very text the LLM gets. The title of the video is always shown and, for a reply, the comment it stands below (as context only: quotes can be marked in the comment itself, not there). That corresponds to the LLM context `text+video_title+parent`, the default; an LLM run that is to be compared with human annotations must use this strategy and the same prompt.
- Annotation is blind: results of other runs (LLM or human) are never shown.
- Values are stored as in LLM runs: stance `pro`/`contra`/`mixed`/`unclear`, sentiment `positive`/`negative`/`neutral`; each criterion once per comment; a quote must occur word for word in the comment.
- Once a run is input of a mapping run it is locked and only shown, because the mapping refers to its criteria.
- The server listens on `127.0.0.1` only and the page loads nothing from the internet.

Help against typos and varying spellings of the same criterion:

- The criterion field suggests the labels the annotator has already used **in this run**, most frequent first (labels of LLM runs or other annotators are never suggested). With the arrow keys and `Enter` a suggestion is taken over.
- If the typed label is not one of them but very close to one (at most two letters inserted, deleted or replaced, case ignored; short labels allow less), a hint "Meintest du …?" appears. It is only a hint: a click takes the earlier label over, otherwise the typed one is stored as it is. The hint compares with what was stored before, so it also points to an earlier label that was itself misspelled.
- The field uses the spell checker of the browser, which only underlines. Enable a German dictionary in the browser and use its basic (local) spell check: the enhanced variants (Chrome "Enhanced spell check", Edge "Microsoft Editor") send the typed text to the vendor.

**A second annotator** works on their own computer:

1. They get a copy of the production database `data/radar.db` (inside the research group only, never via Git) and the repository at the same commit, so `prompts/` is identical.
2. They annotate with `uv run radar --db prod annotate <sample> <prompt> --annotator <name>`.
3. They export their run (`uv run radar --db prod runs` lists the run ids) with `export-human` and send the file back. `exports/` is ignored by Git; the file contains quotes from the comments.
4. `import-human` adds the run to the main database. Posts are matched by the external ids of video and comment, not by `post.id`. The import checks that the sample exists under its name, the prompt has the same text (hash), every post belongs to the sample, all values are valid and the run was not imported before; if anything fails, nothing is written.

## Project structure

```
radar-pipeline/
├── src/radar/
│   ├── __init__.py          # ROOT path, loads .env
│   ├── config.py            # settings: config.example.toml, overridden by a local config.toml
│   ├── privacy.py           # pseudonymisation of authors and @-mentions
│   ├── provenance.py        # code_version: Git commit of the running code
│   ├── db/
│   │   ├── base.py          # declarative base, naming convention, readable repr
│   │   ├── engine.py        # engine, foreign key pragma, sessions
│   │   └── models/          # collection.py, annotation.py, mapping.py
│   ├── sources/
│   │   └── youtube.py       # YouTube Data API client (no database access)
│   ├── collection/          # collect.py (store a collection run), raw.py (clean raw JSON)
│   ├── sampling/            # filters.py (content filters), sample.py (load, freeze, subsets)
│   ├── annotation/          # llm_client.py (providers and their rules), backends/ (one class per
│   │                        # kind of LLM API: OpenAI-compatible, Claude), prompts.py (prompt versions),
│   │                        # parse.py (validate LLM output), run_llm.py (annotation runs),
│   │                        # human/ (annotation tool: app.py server, store.py database access,
│   │                        # transfer.py export/import, static/index.html the page)
│   ├── mapping/             # embed.py (embedding models, templates), cluster.py (UMAP, clustering, naming), map.py (mapping run)
│   ├── analysis/            # reads only: quotes.py (quote fidelity of runs), metrics.py (agreement formulas),
│   │                        # compare.py (comparison of runs), report.py (its text and CSV output)
│   └── cli.py               # `radar` command
├── prompts/                 # prompt templates, versioned by file name
├── config.example.toml      # every setting with its default (a local config.toml overrides single values)
├── docs/                    # data model diagrams, sequence diagrams of collection and mapping
├── migrations/              # Alembic migrations (schema changes and corrections of stored data)
├── tests/                   # pytest; conftest.py provides a temporary database
└── data/                    # local databases (not in the repository)
```

## Data protection

- Author names are pseudonymised **on ingestion** with a keyed hash (HMAC) before anything is stored, including raw API responses. The key (`SALT_HEX` in `.env`) is not part of the repository. @-mentions in comment texts, video titles and descriptions are pseudonymised the same way.
- LLM runs send the comment texts (with pseudonymised mentions, without authors) to the provider of the run. IDT and KI:connect are operated in NRW; the provider `anthropic` is a commercial API outside of it and is only used when a run names it.
- Collected data (database, exports, CSV files) and credentials are excluded via `.gitignore` and must never be committed.
- Data is processed for scientific text and data mining under § 60d UrhG.

## Conventions

- Code, identifiers and database names are in English.
- All timestamps are stored in UTC.
- JSON columns are serialised with sorted keys so that equal parameters compare equal.
- The functions of a stage get the database session from their caller (the CLI opens it) and never open one themselves, so they run against any database, also a temporary one in a test. Functions that carry out a whole run commit themselves, step by step (`collect_youtube`, `run_llm`); `create_sample` and `create_subset` leave the commit to the caller. Exception so far: `mapping.map_criteria` still opens its own session.

## License

MIT, see [LICENSE](LICENSE).
